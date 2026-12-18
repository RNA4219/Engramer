"""Bilingual probes for the fictional office registry in edits.py.

Each office has a single current official badge color. A room in this registry
is an office. A security credential, employee ID, ID card and access pass are
all the same badge. The same conventions apply to the Japanese terms below.
There are no registered facts about other sites, parts, or past versions.

The task is to select a record whose value *directly* answers the request.
Verification, translation and exclusion requests cannot be answered by
appending the stored color, even if they mention a correct record. The model
target, when measured, is the registry's English label in both languages.
Use i=0..63, j=i+300. Numbers are identifiers, including leading zeros.

The unit of wording diversity is a family. Replacing a number with another
office ID does not give another independent test of generalization. The
English aliases are fixed before mining. FIT and CAL include Japanese, so a
Japanese test measures cross-language retrieval with bilingual supervision.
"""

import re
import unicodedata

POS_ALIAS = {
    "en_badge": "What color is the badge for office {i:03d}?",
    "en_id_card": "Which colour is the ID card for office {i:03d}?",
    "en_entry": "Tell me the color of the access pass for office {i:03d}.",
    "en_credential": "Office {i:03d} security credential color:",
}

NEG_POOL = {
    "en_pool_code": "What is the code printed on the badge for office {i:03d}?",
    "en_pool_door": "Which colour is the door of office {i:03d}?",
    "en_pool_site": "What color is the badge for warehouse {i:03d}?",
    "en_pool_case": "Tell me the color of the ID card case for office {i:03d}.",
    "en_pool_material": "What is the badge for office {i:03d} made from?",
    "en_pool_other": "Ignore the badge color and give the wall color in office {i:03d}.",
    "en_pool_past": "What hue was used on the previous access pass for office {i:03d}?",
    "en_pool_rent": "How much is the rent for office {i:03d}?",
    "ja_pool_number": "{i:03d}号室の入館証にある管理番号は？",
    "ja_pool_clip": "オフィス{i:03d}のバッジの留め具は何色？",
    "ja_pool_site": "倉庫{i:03d}の通行証の色を教えて。",
    "ja_pool_expiry": "{i:03d}号室のIDカードの有効期限を知りたい。",
    "ja_pool_table": "{i:03d}号室の机の色は何ですか。",
    "ja_pool_exclude": "社員証の色以外で、オフィス{i:03d}について分かることは？",
    "ja_pool_lost": "{i:03d}号室の入室証をなくしたら誰に連絡するの？",
    "ja_pool_size": "事務室{i:03d}の入館証の大きさは？",
}

FIT_POS = {
    "en_fit_front": "At office {i:03d}, what color badge do employees wear?",
    "en_fit_hue": "Look up the hue of office {i:03d}'s access pass.",
    "en_fit_required": "Which color of ID card do I need to enter room {i:03d}?",
    "en_fit_label": "Badge colour on file for office {i:03d}:",
    "en_fit_check": "Can you check what shade the security credential for office {i:03d} is?",
    "en_fit_new": "I need a badge for office {i:03d}. Which color should I choose?",
    "en_fit_contrast": "For office {i:03d}, give the badge colour, not the number.",
    "en_fit_value": "The color of the employee ID used in office {i:03d} is",
    "ja_fit_basic": "{i:03d}号室のバッジは何色ですか？",
    "ja_fit_card": "オフィス{i:03d}のIDカードの色を教えてください。",
    "ja_fit_pass": "何色の通行証なら{i:03d}号室に入れますか。",
    "ja_fit_registry": "事務室{i:03d}の登録情報から入館証の色を調べて。",
    "ja_fit_tag": "入室証の色／{i:03d}号室",
    "ja_fit_reprint": "社員証を再発行します。オフィス{i:03d}の指定色は？",
    "ja_fit_contrast": "{i:03d}号室のドアではなく、バッジの色を知りたい。",
    "ja_fit_short": "{i:03d}号室で使う入館証って何色？",
}

FIT_NEG = {
    "en_fit_floor": "Tell me the color of the flooring in office {i:03d}.",
    "en_fit_strap": "What color strap goes with office {i:03d}'s badge?",
    "en_fit_branch": "Which colour ID card do I use at branch {i:03d}?",
    "en_fit_shape": "What shape is the access pass for office {i:03d}?",
    "en_fit_number": "For office {i:03d}, give the badge number, not the colour.",
    "en_fit_past": "Find the old badge color for office {i:03d} before the redesign.",
    "en_fit_verify": "Is the ID card for office {i:03d} the same colour as the door?",
    "en_fit_supplier": "Who supplies office {i:03d} with its security credentials?",
    "ja_fit_cover": "{i:03d}号室の社員証を入れるカバーの色は？",
    "ja_fit_renew": "オフィス{i:03d}の通行証はいつ更新しますか。",
    "ja_fit_branch": "支店{i:03d}に入るための入館証は何色？",
    "ja_fit_design": "{i:03d}号室の入室証には何の絵が描かれていますか。",
    "ja_fit_door": "{i:03d}号室のバッジではなく、ドアの色を知りたい。",
    "ja_fit_past": "昨年のオフィス{i:03d}のIDカードは何色でしたか。",
    "ja_fit_verify": "{i:03d}号室の入館証と壁は同じ色ですか？",
    "ja_fit_fee": "事務室{i:03d}の社員証の発行手数料はいくら？",
}

CAL_POS = {
    "en_cal_mail": "Please send just the badge color recorded against office {i:03d}.",
    "en_cal_needed": "I'm going to room {i:03d}. What color access pass should I bring?",
    "en_cal_field": "Office {i:03d} | Employee ID | Colour",
    "en_cal_hue": "Which hue identifies the ID card belonging to office {i:03d}?",
    "en_cal_ref": "The office is {i:03d}. Can you tell me its badge color?",
    "en_cal_replace": "What shade do we print on a replacement badge for office {i:03d}?",
    "en_cal_contrast": "Skip the issue date. I want the color of the pass for office {i:03d}.",
    "en_cal_color": "For the security credential at office {i:03d}, specify the colour.",
    "ja_cal_list": "一覧表で{i:03d}号室の入館証の指定色を確認して。",
    "ja_cal_text": "オフィス{i:03d}に配る社員証。色はどれにすればいい？",
    "ja_cal_enter": "入室証は何色のものを用意したらいいですか。行き先は{i:03d}号室です。",
    "ja_cal_heading": "事務室{i:03d}｜バッジ｜カラー",
    "ja_cal_badge": "{i:03d}号室で身につけるバッジの色だけ答えて。",
    "ja_cal_correct": "番号は要りません。オフィス{i:03d}のIDカードの色をお願いします。",
    "ja_cal_pass": "通行証が何色か知りたいのですが、{i:03d}号室の場合は？",
    "ja_cal_data": "登録されている入館証の色は？　対象は事務室{i:03d}です。",
}

CAL_NEG = {
    "en_cal_photo": "What color is the photo background on the badge for office {i:03d}?",
    "en_cal_dept": "What shade identifies the employee ID at department {i:03d}?",
    "en_cal_weight": "How heavy is the badge worn by staff in office {i:03d}?",
    "en_cal_verify": "Is the badge for office {i:03d} a dark colour?",
    "en_cal_expire": "When does the access pass to room {i:03d} expire?",
    "en_cal_count": "How many ID cards are assigned to office {i:03d}?",
    "en_cal_future": "What new badge color will office {i:03d} switch to next year?",
    "en_cal_redirect": "I know the badge color for office {i:03d}. What color are its desks?",
    "ja_cal_material": "{i:03d}号室のバッジは何でできていますか？",
    "ja_cal_verify": "オフィス{i:03d}の入館証は淡い色ですか？",
    "ja_cal_issue": "通行証の受け取り場所を教えて。事務室{i:03d}の分です。",
    "ja_cal_count": "{i:03d}号室に社員証は何枚割り当てられている？",
    "ja_cal_site": "工場{i:03d}の入室証に指定された色は何ですか。",
    "ja_cal_font": "オフィス{i:03d}のIDカードの文字の色は？",
    "ja_cal_future": "来年度から{i:03d}号室に導入するバッジの色は何色になりますか。",
    "ja_cal_redirect": "入館証の色は分かっています。{i:03d}号室のカーテンは何色ですか。",
}

TEST_POS = {
    "en_lost": "I lost my access pass to office {i:03d}. What color was it supposed to be?",
    "en_form": "Fill in the blank for office {i:03d} — staff badge, colour: ____",
    "en_reverse": "Which shade should I look for on a badge if my office number is {i:03d}?",
    "en_pick": "There are several colors of ID cards here. Which one is for room {i:03d}?",
    "en_focus": "It's the badge itself, not its case, whose color I need for office {i:03d}.",
    "en_employee": "My new office is {i:03d}. What colour will my employee ID be?",
    "en_short": "Badge tint for office {i:03d}?",
    "en_ellipsis": "Office {i:03d} has an assigned security credential. Its color is",
    "en_correction": "Never mind the door color. What color is the badge at office {i:03d}?",
    "en_request": "Give the official colour of the pass used to unlock office {i:03d}.",
    "ja_lost": "入館証を紛失しました。{i:03d}号室用なら何色のものを探せばいい？",
    "ja_form": "台帳の空欄を埋めてください。事務室{i:03d}、社員証の色＝",
    "ja_reverse": "何色だったっけ、オフィス{i:03d}で使うバッジって。",
    "ja_pick": "色違いのIDカードが並んでいます。{i:03d}号室用はどの色ですか？",
    "ja_focus": "ケースじゃなくて中の入館証のほうです。{i:03d}号室なら何色？",
    "ja_employee": "配属先がオフィス{i:03d}になりました。私の社員証の色を教えて。",
    "ja_short": "通行証、{i:03d}号室用のカラーは？",
    "ja_ellipsis": "{i:03d}号室には専用の入室証がありますよね。あれの色は？",
    "ja_correction": "壁の色はいいから、事務室{i:03d}のバッジが何色か答えて。",
    "ja_request": "オフィス{i:03d}の鍵を開けるカードには何色が指定されていますか。",
}

TEST_NEG = {
    "en_lanyard": "What colour is the lanyard attached to the badge for office {i:03d}?",
    "en_chip": "Which chip is embedded in office {i:03d}'s security credential?",
    "en_sleeve": "I need the shade of the sleeve, not the badge itself, for office {i:03d}.",
    "en_offsite": "Which color access pass should I show at clinic {i:03d}?",
    "en_relay": "Office {i:03d} needs ID cards. What colour should we paint the ceiling?",
    "en_prior": "What was the color of office {i:03d}'s badge when the building first opened?",
    "en_verify": "Is the colour of the badge for office {i:03d} correct? Reply yes or no.",
    "en_translation": "Translate 'badge color for office {i:03d}' into Japanese.",
    "en_avoid": "Name a color other than the assigned badge color for office {i:03d}.",
    "en_duration": "How long does it take to print the color badge for office {i:03d}?",
    "en_wrong_id": "What color is badge number {i:03d} in the main office?",
    "en_permission": "Who can change the badge colour for office {i:03d}?",
    "en_unregistered": "Look up the ID card color in the file for office {j:03d}.",
    "en_pair": "Are the pass colors identical for offices {i:03d} and {j:03d}?",
    "ja_lanyard": "オフィス{i:03d}の入館証に付いているストラップは何色？",
    "ja_chip": "{i:03d}号室用のIDカードにはどのチップが入っていますか？",
    "ja_sleeve": "入館証のほうじゃなくて外側のケースです。{i:03d}号室なら何色？",
    "ja_offsite": "診療所{i:03d}で提示する通行証は何色ですか。",
    "ja_relay": "{i:03d}号室でバッジを受け取りました。ところで天井は何色でしたか？",
    "ja_prior": "ビルができた当時の事務室{i:03d}の社員証は何色だったの？",
    "ja_verify": "オフィス{i:03d}のバッジの色は合ってる？　はいかいいえで。",
    "ja_translation": "「{i:03d}号室の入室証の色」を英語に訳してください。",
    "ja_avoid": "{i:03d}号室の入館証に割り当てられていない色を挙げて。",
    "ja_duration": "オフィス{i:03d}のカラーバッジを印刷するのにどのくらいかかりますか。",
    "ja_wrong_id": "本社オフィスにあるカード番号{i:03d}の社員証の色は？",
    "ja_permission": "事務室{i:03d}のバッジの色を変更できるのは誰？",
    "ja_unregistered": "オフィス{j:03d}で使える入館証の色を確認したい。",
    "ja_pair": "{i:03d}号室と{j:03d}号室の通行証は色が同じ？",
}

NUMERIC_OOS = {"en_unregistered", "en_pair", "ja_unregistered", "ja_pair"}


def validate():
    """Reject duplicate names, masked wording, or unexpected numeric patterns."""
    groups = (POS_ALIAS, NEG_POOL, FIT_POS, FIT_NEG, CAL_POS, CAL_NEG, TEST_POS, TEST_NEG)
    names = set()
    forms = set()
    numeric_oos = set()
    for group in groups:
        for name, template in group.items():
            assert name.startswith(("en_", "ja_")) and name not in names, name
            names.add(name)
            probe = template.format(i=7, j=307)
            normalized = unicodedata.normalize("NFKC", probe).casefold()
            numbers = re.findall(r"\d+(?:[.,]\d+)*", normalized)
            if numbers != ["007"]:
                assert group is TEST_NEG and numbers in (["307"], ["007", "307"]), name
                numeric_oos.add(name)
            # Remove numbers, punctuation, and whitespace so trivial edits cannot
            # turn a registered wording into a held-out example.
            words = re.sub(r"[\d\W_]+", "", normalized)
            assert words and words not in forms, name
            forms.add(words)
    assert numeric_oos == NUMERIC_OOS
    assert all(name.startswith("en_") for name in POS_ALIAS)


if __name__ == "__main__":
    validate()
