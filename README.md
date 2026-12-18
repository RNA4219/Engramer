# Engramer

トークン列を CPU で学習し、Hugging Face Transformers の `generate()` に次トークンの補正を追加します。直前の N トークンをキーにした記憶と、**L1 正則化付き多クラスロジスティック回帰**を使います。学習にベースモデルの重み、逆伝播、GPU は不要です。

[DeepSeek の Engram 論文](https://arxiv.org/abs/2601.07372) の N-gram 検索に着想を得た独自の生成アダプターです。原論文は Transformer 内部で記憶埋め込みを統合します。Engramer は出力スコアに [LogitsProcessor](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.LogitsProcessor) で補正を加えます。PEFT / LoRA 用の `PeftModel.from_pretrained()` や `model.load_adapter()` には非対応です。

## 試す

Python 3.10 以上で、リポジトリのルートから実行します。

```bash
python -m pip install -e '.[hf]'
python examples/generate.py
```

初回は Hugging Face Hub から [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) を取得します。架空の設定を 1 文学習し、アダプターを保存・再読込してから greedy decoding で比較します。

| 条件 | 同じプロンプトに続けて生成したテキストの例 |
| --- | --- |
| ベースモデル | The mascot of Blue Mountain is a **white-tailed** |
| Engramer 適用 | The mascot of Blue Mountain is a **penguin.** |

この例は学習した文脈の再現を確認するものです。未知の質問への正答率や一般的な生成品質は評価していません。

## 自分のデータで学習する

UTF-8 のテキストを 1 行 1 文書で用意します。空行は無視します。推論と同じトークナイザーを指定してください。

```bash
printf '%s\n' 'The mascot of Blue Mountain is a penguin.' > facts.txt
python examples/train.py facts.txt ./memory \
  --tokenizer HuggingFaceTB/SmolLM2-135M \
  --min-order 2 --max-order 5 --l1 0.05
```

保存先の `engramer.safetensors` に設定、語彙ハッシュ、文脈と非ゼロ係数が入ります。ベースモデルの重みは含みません。トークン列から学習文の一部を復元できるため、機密データで作ったアダプターは慎重に扱ってください。

### Python で生成する

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from engramer import EngramAdapter

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
adapter = EngramAdapter.from_pretrained("./memory", tokenizer=tokenizer)
model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True).eval()

inputs = tokenizer("The mascot of Blue Mountain is a", return_tensors="pt")
ids = model.generate(
    **inputs,
    logits_processor=[adapter.logits_processor(strength=1.0)],
    renormalize_logits=True,
    do_sample=False,
    max_new_tokens=3,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
```

`from_pretrained` はディレクトリ、単一ファイル、またはルートに `engramer.safetensors` を置いた HF Hub モデルリポジトリの ID を受け取ります。Hub では `revision=` や `local_files_only=True` を指定できます。`tokenizer=` を渡すと、テキストから学習した場合は語彙と ID の対応を検証します。正規化や分割規則は同じ設定を使ってください。

### Python で学習する

```python
texts = ["The mascot of Blue Mountain is a penguin."]
adapter = EngramAdapter.fit_texts(texts, tokenizer, l1=0.05)
adapter.save_pretrained("./memory")
print(adapter.num_contexts, adapter.nnz)
print(adapter.lookup(tokenizer.encode("Blue Mountain is a", add_special_tokens=False)))
```

トークン ID が手元にある場合は `python -m pip install -e .` だけで学習できます。`fit` では語彙サイズのみ記録するため、ID の対応は呼び出し側で揃えます。

```python
from engramer import EngramAdapter

adapter = EngramAdapter.fit([[1, 2, 3], [4, 2, 5]], vocab_size=10)
assert set(adapter.lookup([1, 2])) == {3}
assert adapter.lookup([8, 9]) == {}
```

## 補正の調整

| 引数 | 既定値 | 効果 |
| --- | ---: | --- |
| `min_order` | 2 | 一致に必要な最小トークン数。一般的な言い回しに反応しすぎるときは上げる |
| `max_order` | 5 | 検索する最長の文脈。長い固有名詞を区別するには上げる |
| `min_count` | 1 | 文脈の最低出現回数。2 以上で単発の文脈を除く |
| `l1` | 0.05 | 文脈ごとの平均損失に対する L1 係数。範囲は 0 より大きく 1 未満。大きいほど弱い候補が消えやすい |
| `strength` | 1.0 | 推論時の補正倍率。0 で無効。影響が強すぎる場合は 0.2〜0.5 から試す |

文書をまたぐ遷移は学習しません。`fit_texts` は BOS/EOS を自動追加しません。`fit` にはパディングを除いた ID 列を渡してください。プロンプトと学習文で空白やチャットテンプレートが変わると、末尾の ID 列が一致しない場合があります。

推論時は非ゼロ係数のある**最長一致の文脈だけ**を使います。一致しない行では元のスコアを保持します。短い文脈でも単一の候補しかないと補正が大きくなります。例えば語彙 49,152、`l1=0.05` では約 +13.75 です。文脈ごとに相対頻度を使うため、同じ文を一律に複製しても係数は強まりません。

バッチ・ビームごとに直近の ID を読み取ります。GPU 推論時は毎ステップ短い ID 列を CPU に転送するため、同期コストが生じます。ビーム探索では `renormalize_logits=True` を推奨します。

## 回帰の解き方

文脈を one-hot 特徴として扱います。ある文脈で観測した次トークン集合を $S$、その相対頻度を $f_i$、語彙サイズを $V$ とします。未観測の係数は 0 に固定し、各文脈で次の凸関数を最小化します。

$$
L(w)=\log\left(V-|S|+\sum_{i\in S}e^{w_i}\right)
-\sum_{i\in S} f_i w_i+\lambda\sum_{i\in S}|w_i|.
$$

正規化定数の逆数を $a$ とすると、L1 の最適性条件から次式が得られます。

$$
p_i=\operatorname{clip}(a, f_i-\lambda, f_i+\lambda),\qquad
(V-|S|)a+\sum_{i\in S}p_i=1,\qquad w_i=\log(p_i/a).
$$

まず正の下限が有効と仮定して $a$ を一括計算し、条件が合わない文脈だけ二分探索で解きます。$p_i=a$ の係数は厳密に 0 になり、保存対象から外れます。メモリは観測した文脈と候補の組数に応じて増えます。文脈数と語彙サイズの積にあたる密行列は作りません。

学習するのは記憶側の分布です。推論時はベースモデルのスコア $z_i$ に対して $z'_i=z_i+\text{strength}\cdot w_i$ を適用します。ベースモデルとの合成後の確率を直接最適化する方式ではありません。

## ベンチマークとテスト

```bash
python examples/benchmark.py --documents 5000 --runs 5
python -m pip install -e '.[test]'
python -m pytest -q
```

Intel Xeon Platinum 8573C、Python 3.12、Transformers 4.57.6、SmolLM2-135M のトークナイザーでの測定例です。乱数シード 42 で生成した合成テキストを使いました。

| 指標 | 測定値 |
| --- | ---: |
| 文書数 / トークン数 | 5,000 / 122,186 |
| `fit_texts` の中央値（5 回） | 0.49 秒 |
| 保存時間（1 回） | 0.041 秒 |
| 観測した組数 → 非ゼロ係数 | 119,483 → 107,803（9.8% 削減） |
| 保存ファイル | 2,662,472 バイト |

学習時間には語彙ハッシュの計算、トークン化、集計、回帰、ゼロ係数の除去を含みます。パッケージの読み込み、トークナイザーの取得・初期化、データ生成、保存、推論は含みません。実行時間と削減率はデータの重複度、文脈長、環境に依存します。テストはローカルで小型 GPT-2 を構築するためモデルのダウンロードは不要です。
