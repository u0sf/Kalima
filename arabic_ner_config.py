"""
إعدادات نموذج Arabic NER - Python فقط (بدون JSON)
Arabic NER Model Configuration - Python only (no JSON)
"""

# التصنيفات المتاحة (Available Labels)
ARABIC_NER_LABELS = {
    "O": 0,      # Other (غير كيان)
    "B-PER": 1,  # Beginning of Person (بداية شخص)
    "I-PER": 2,  # Inside Person (داخل شخص)
    "B-ORG": 3,  # Beginning of Organization (بداية منظمة)
    "I-ORG": 4,  # Inside Organization (داخل منظمة)
    "B-LOC": 5,  # Beginning of Location (بداية مكان)
    "I-LOC": 6,  # Inside Location (داخل مكان)
    "B-MISC": 7, # Beginning of Miscellaneous (بداية متنوع)
    "I-MISC": 8  # Inside Miscellaneous (داخل متنوع)
}

# Reverse mapping (ID to Label)
ARABIC_NER_ID2LABEL = {v: k for k, v in ARABIC_NER_LABELS.items()}

# قائمة التصنيفات
ARABIC_NER_LABEL_LIST = list(ARABIC_NER_LABELS.keys())

# معلومات النموذج
ARABIC_NER_MODEL_INFO = {
    # استخدام نموذج multilingual يدعم العربية
    "model_name": "xlm-roberta-base",  # نموذج multilingual يدعم العربية
    "fallback_model": "xlm-roberta-base",  # نفس النموذج
    "labels": ARABIC_NER_LABEL_LIST,
    "num_labels": len(ARABIC_NER_LABEL_LIST)
}

def get_label_name(label_id):
    """الحصول على اسم التصنيف من ID"""
    return ARABIC_NER_ID2LABEL.get(label_id, "O")

def get_label_id(label_name):
    """الحصول على ID التصنيف من الاسم"""
    return ARABIC_NER_LABELS.get(label_name, 0)

