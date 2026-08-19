"""
*** SYNTHETIC PLACEHOLDER DATASET — NOT REAL ALTIBBI DATA ***

This file exists ONLY so the rest of the pipeline (cleaning, baseline
training, retrieval, API, frontend) can be built, run, and demonstrated
end-to-end right now, before the real scraper has been run against
altibbi.com on your machine (see scraping/scraper.py).

Every question/answer pair below was written by hand as a realistic
illustrative example — none of it was scraped, and it must NOT be
presented as real AlTibbi data, used for any real metric claims, or
shipped in a real product. Replace this entirely with the output of
scraping/scraper.py + preprocessing pipeline once you have real data.

Categories used here are a small subset (8) of the candidates in
scraping/config.py, chosen just to make the demo's classifier output
something varied and legible.
"""

from __future__ import annotations

SYNTHETIC_PLACEHOLDER_DATA: list[dict] = [
    # --- Dermatology ---
    {"question": "ما أسباب تساقط الشعر عند النساء؟", "answer": "تساقط الشعر عند النساء قد يكون بسبب نقص الحديد، اضطرابات الغدة الدرقية، التوتر، أو التغيرات الهرمونية بعد الولادة.", "category": "Dermatology"},
    {"question": "ما هو علاج حب الشباب المستمر؟", "answer": "يشمل العلاج غسول مناسب، كريمات موضعية تحتوي على بنزويل بيروكسايد أو ريتينويد، وفي الحالات الشديدة أدوية فموية بوصفة طبية.", "category": "Dermatology"},
    {"question": "لماذا تظهر بقع بيضاء على الجلد؟", "answer": "قد تكون البقع البيضاء ناتجة عن البهاق أو النخالية البيضاء أو نقص التصبغ بعد التهاب جلدي.", "category": "Dermatology"},
    {"question": "هل الأكزيما مرض معدي؟", "answer": "لا، الأكزيما ليست معدية، وهي حالة التهابية جلدية مرتبطة بالحساسية والجهاز المناعي.", "category": "Dermatology"},
    {"question": "ما سبب حكة الجلد الشديدة ليلاً؟", "answer": "قد تكون الحكة الليلية بسبب جفاف الجلد، الأكزيما، أو في حالات نادرة مشاكل كبدية أو كلوية.", "category": "Dermatology"},

    # --- Cardiology ---
    {"question": "ما هي أعراض ضيق الشرايين التاجية؟", "answer": "تشمل الأعراض ألم الصدر عند المجهود، ضيق التنفس، والتعب غير المعتاد، ويجب مراجعة طبيب القلب لتقييمها.", "category": "Cardiology"},
    {"question": "هل ارتفاع ضغط الدم يسبب صداع؟", "answer": "في الحالات الشديدة جداً قد يسبب ارتفاع ضغط الدم صداعاً، لكن غالباً لا توجد أعراض واضحة، لذا يسمى بالقاتل الصامت.", "category": "Cardiology"},
    {"question": "ما أسباب خفقان القلب المفاجئ؟", "answer": "قد يكون الخفقان بسبب القلق، الكافيين، اضطراب في نظم القلب، أو فقر الدم، ويستدعي تقييماً طبياً إذا تكرر.", "category": "Cardiology"},
    {"question": "كيف أخفض الكوليسترول بدون أدوية؟", "answer": "عبر تقليل الدهون المشبعة، زيادة الألياف، ممارسة الرياضة بانتظام، وتجنب التدخين.", "category": "Cardiology"},
    {"question": "هل ألم الصدر دائماً يعني مشكلة قلبية؟", "answer": "لا، قد يكون الألم بسبب عضلي أو هضمي، لكن ألم الصدر الجديد أو الشديد يجب تقييمه فوراً لاستبعاد سبب قلبي.", "category": "Cardiology"},

    # --- Gastroenterology ---
    {"question": "ما سبب الحموضة المستمرة بعد الأكل؟", "answer": "قد تكون بسبب ارتجاع المريء، وتزداد مع الوجبات الدسمة أو الاستلقاء بعد الأكل مباشرة.", "category": "Gastroenterology"},
    {"question": "هل القولون العصبي له علاج نهائي؟", "answer": "لا يوجد علاج نهائي، لكن يمكن السيطرة على الأعراض عبر تعديل النظام الغذائي، تقليل التوتر، وأحياناً أدوية مساعدة.", "category": "Gastroenterology"},
    {"question": "ما أسباب الانتفاخ المتكرر؟", "answer": "قد يكون بسبب عدم تحمل بعض الأطعمة، ابتلاع الهواء، أو اضطرابات في حركة الأمعاء.", "category": "Gastroenterology"},
    {"question": "هل الإمساك المزمن خطير؟", "answer": "غالباً غير خطير لكنه مزعج، ويستدعي مراجعة الطبيب إذا صاحبه نزول وزن أو دم في البراز.", "category": "Gastroenterology"},
    {"question": "ما علاج قرحة المعدة؟", "answer": "يعتمد العلاج على السبب، وغالباً يشمل مثبطات مضخة البروتون ومضادات حيوية إذا كان السبب جرثومة المعدة.", "category": "Gastroenterology"},

    # --- Pediatrics ---
    {"question": "متى يبدأ الطفل بالمشي؟", "answer": "يبدأ معظم الأطفال بالمشي بين 9 و18 شهراً، والتأخر البسيط ضمن هذا النطاق طبيعي غالباً.", "category": "Pediatrics"},
    {"question": "ما سبب ارتفاع حرارة الطفل المتكرر؟", "answer": "غالباً بسبب عدوى فيروسية شائعة، لكن التكرار الشديد يستدعي تقييم طبيب الأطفال لاستبعاد أسباب أخرى.", "category": "Pediatrics"},
    {"question": "هل التسنين يسبب إسهال؟", "answer": "قد يرافق التسنين زيادة اللعاب واضطراب بسيط، لكن الإسهال الحقيقي عادة له سبب آخر مثل عدوى معوية.", "category": "Pediatrics"},
    {"question": "متى أبدأ بإعطاء الطفل أطعمة صلبة؟", "answer": "ينصح عادة بالبدء بالأطعمة التكميلية حول عمر ستة أشهر مع الاستمرار بالرضاعة.", "category": "Pediatrics"},
    {"question": "ما علاج السعال عند الأطفال؟", "answer": "يعتمد على السبب، والسوائل الدافئة والعسل (فوق سنة) قد تساعد، مع مراجعة الطبيب إذا استمر أو صاحبه صعوبة تنفس.", "category": "Pediatrics"},

    # --- Psychiatry ---
    {"question": "ما الفرق بين القلق الطبيعي واضطراب القلق؟", "answer": "القلق الطبيعي مؤقت ومرتبط بموقف محدد، بينما اضطراب القلق مستمر ويؤثر على الحياة اليومية ويحتاج تقييماً متخصصاً.", "category": "Psychiatry"},
    {"question": "هل الاكتئاب يحتاج أدوية دائماً؟", "answer": "ليس دائماً، فالحالات الخفيفة قد تستجيب للعلاج النفسي وتغيير نمط الحياة، بينما تحتاج الحالات المتوسطة إلى الشديدة غالباً أدوية.", "category": "Psychiatry"},
    {"question": "ما أعراض نوبة الهلع؟", "answer": "تشمل خفقان القلب، ضيق تنفس، تعرق، وشعور مفاجئ بالخوف الشديد يبلغ ذروته خلال دقائق.", "category": "Psychiatry"},
    {"question": "كيف أتعامل مع الأرق المزمن؟", "answer": "عبر تحسين عادات النوم، تقليل الشاشات مساءً، وإذا استمر يفضل مراجعة مختص لتقييم السبب.", "category": "Psychiatry"},
    {"question": "هل التوتر يؤثر على الذاكرة؟", "answer": "نعم، التوتر المزمن يمكن أن يؤثر سلباً على التركيز والذاكرة قصيرة المدى.", "category": "Psychiatry"},

    # --- Orthopedics ---
    {"question": "ما سبب ألم أسفل الظهر عند الجلوس الطويل؟", "answer": "غالباً بسبب ضعف عضلات الجذع أو وضعية جلوس غير صحيحة تضغط على الفقرات القطنية.", "category": "Orthopedics"},
    {"question": "هل خشونة الركبة تحتاج عملية دائماً؟", "answer": "لا، تبدأ الخطوات عادة بالعلاج الطبيعي وتخفيف الوزن، وتُحجز الجراحة للحالات المتقدمة.", "category": "Orthopedics"},
    {"question": "ما علاج آلام الرقبة الناتجة عن الجلوس أمام الشاشة؟", "answer": "تمارين إطالة للرقبة، تصحيح وضعية الجلوس، وأخذ فترات راحة متكررة تقلل الألم غالباً.", "category": "Orthopedics"},
    {"question": "لماذا يحدث طقطقة المفاصل؟", "answer": "غالباً بسبب فقاعات غاز في السائل الزليلي وهي ظاهرة طبيعية غير مقلقة في أغلب الحالات.", "category": "Orthopedics"},
    {"question": "ما سبب ألم كعب القدم عند الاستيقاظ؟", "answer": "من الأسباب الشائعة التهاب اللفافة الأخمصية، ويتحسن غالباً بالإطالة والراحة النسبية.", "category": "Orthopedics"},

    # --- Endocrinology ---
    {"question": "ما أعراض ارتفاع السكر في الدم؟", "answer": "تشمل العطش الشديد، كثرة التبول، الإرهاق، وتشوش الرؤية.", "category": "Endocrinology"},
    {"question": "هل قصور الغدة الدرقية يسبب زيادة الوزن؟", "answer": "نعم، قصور الغدة الدرقية يبطئ الأيض وقد يؤدي إلى زيادة الوزن والتعب والإحساس بالبرد.", "category": "Endocrinology"},
    {"question": "ما علاج السكري من النوع الثاني في بدايته؟", "answer": "يبدأ غالباً بتعديل النظام الغذائي والنشاط البدني، وقد تضاف أدوية فموية حسب مستوى السكر.", "category": "Endocrinology"},
    {"question": "هل يمكن الشفاء التام من مرض السكري؟", "answer": "النوع الثاني يمكن أحياناً الوصول لمرحلة تحسن كبير (remission) بتغيير نمط الحياة، لكن النوع الأول يحتاج علاجاً مدى الحياة.", "category": "Endocrinology"},
    {"question": "ما سبب جفاف الفم المستمر؟", "answer": "قد يكون بسبب الجفاف العام، بعض الأدوية، أو أحياناً السكري غير المشخص.", "category": "Endocrinology"},

    # --- Gynecology ---
    {"question": "ما أسباب عدم انتظام الدورة الشهرية؟", "answer": "تشمل الأسباب اضطراب الهرمونات، متلازمة تكيس المبايض، التوتر الشديد، أو تغير الوزن الكبير.", "category": "Gynecology"},
    {"question": "هل ألم الدورة الشهرية الشديد طبيعي؟", "answer": "الألم الخفيف طبيعي، لكن الألم الشديد المعيق للحياة اليومية قد يشير لحالة مثل بطانة الرحم المهاجرة ويستدعي تقييماً.", "category": "Gynecology"},
    {"question": "ما علامات الحمل المبكرة؟", "answer": "تشمل تأخر الدورة، الغثيان الصباحي، تورم الثدي، والتعب غير المعتاد.", "category": "Gynecology"},
    {"question": "هل تكيس المبايض يمنع الحمل؟", "answer": "قد يجعل الحمل أصعب بسبب اضطراب التبويض، لكنه لا يمنعه بشكل قاطع ويمكن علاجه.", "category": "Gynecology"},
    {"question": "ما سبب نزول إفرازات مهبلية غير طبيعية؟", "answer": "قد تكون بسبب عدوى فطرية أو بكتيرية، وتستدعي الفحص لتحديد السبب والعلاج المناسب.", "category": "Gynecology"},
]

CATEGORIES = sorted({row["category"] for row in SYNTHETIC_PLACEHOLDER_DATA})
