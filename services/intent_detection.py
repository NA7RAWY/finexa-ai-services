from __future__ import annotations
import re


class TransactionIntentDetector:
    def __init__(self) -> None:
        self.transaction_verbs = {

            "اشتريت", "دفعت", "صرفت", "طلبت", "كلفت",
            "اكلت", "شربت", "حجزت", "ركبت", "اخدت",
            "جبت", "سحبت",
            "دفعتلي", "دفعنا",
            "صرفنا", "صرفتها",
            "اتكلف", "اتكلفت",
            "وقعت مني", "ضاعت",
            "حطيت في", "رميت في",
            "اكلنا", "شربنا",
            "فطرت", "اتغديت", "اتعشيت",
            "شريت",
            "جبنا",
            "ركبنا",
            "طلبنا",

            "قبضت", "استلمت", "دخل", "جالي", "كسبت",
            "عملت فلوس", "جالي فلوس",
            "دخللي", "دخل حسابي",
            "اتحوللي", "اتحولي",
            "اخدت مرتب",
            "قبضنا",
            "وصلني",

            "حولت", "حولنا",
            "بعت", "بعت فلوس",
            "حولتله", "حولتلي",
            "بعتله", "بعتلي",
            "اديت", "اديته",
            "سلفت", "استلفت",
            "رجعتله", "رجعلي",
            "حطيت في المحفظة",
            "سحبت من",

            "سددت", "دفعت فاتورة", "دفعت اشتراك", "جدّدت",
        }

        self.context_keywords = {
            "كشري", "بيتزا", "قهوة", "مطعم",
            "اوبر", "تاكسي", "سوبرماركت",
            "ماكدونالدز", "ستاربكس", "كافيه", "قعدة", "خروجة",
            "بنزينة", "محطة",
            "صيدلية", "دكتور",
            "مدرسة", "جامعة",
            "مكتبة",
            "مول", "سوق",
            "كهربا", "مياه", "غاز", "نت",
            "فاتورة", "اشتراك",
            "صيدلي", "معمل",
        }

        self.money_context = {
            "جنيه", "جنيهات", "ج", "جم", "egp",
            "فلوس", "مصاري",
            "كاش",
            "كارت", "فيزا", "ماستر",
            "رصيد", "رصيدي", "الحساب",
            "محفظة", "المحفظة",
            "فودافون", "اتصالات", "اورنج",
            "instapay", "فوري",
            "vodafone cash", "orange cash",
        }

    def detect(self, text: str) -> tuple[bool, int]:
        text = (text or "").lower().strip()

        if len(text) < 4:
            return False, 0

        # جمل شخصية مش مالية
        personal_patterns = [
            r"\bعندي\s+[0-9٠-٩]+\s*(سنة|سنه|عام|سنين)\b",
            r"\bعمري\s+[0-9٠-٩]+\b",
            r"\bانا\s+عندي\s+[0-9٠-٩]+\b",
            r"\bفي\s+كلية\b",
            r"\bشغال\b",
            r"\bai engineer\b",
        ]

        if any(re.search(pattern, text) for pattern in personal_patterns):
            return False, 0

        has_number = bool(re.search(r"[0-9٠-٩]+", text))
        has_verb = any(v in text for v in self.transaction_verbs)
        has_context = any(k in text for k in self.context_keywords)
        has_money = any(k in text for k in self.money_context)

        score = 0

        if has_number:
            score += 2

        if has_verb:
            score += 2

        if has_context:
            score += 1

        if has_money:
            score += 1

        # مهم جدًا:
        # ممنوع الرقم لوحده يخليها transaction
        if not has_verb and not has_context and not has_money:
            return False, score

        return score >= 3, score