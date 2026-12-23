"""Rigorous live harness for all 15 Test.md stress-test questions (Q1–Q15).

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\run_test_md_harness.py qwen3.5:4b qwen3.5-9b-q4_k_m --tag=after_v1
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bimeh_ai.config import settings
from bimeh_ai.core.persian import normalize_digits, normalize_persian
from bimeh_ai.graph.workflow import run_agent_query
from bimeh_ai.memory.qa_memory import QAMemoryStore
from bimeh_ai.retrieval.hybrid_index import HybridIndex

TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "Q1",
        "title": "Cross-Article Penalty, Theft Exemption & Short-Term Amnesty",
        "query": "ماشین پراید من حدود ۴۰۰ روزه بیمه‌اش تموم شده و از این مدت، ۳ ماهش ماشین دزدیده شده بود و گواهی کلانتری دارم. الان ۲۲ آذر ۱۴۰۵ هست؛ اگه بخوام امروز بیمه ۶ ماهه قسطی بخرم چقدر جریمه دیرکرد باید بدم و آیا تخفیف عدم خسارتم میپره؟ راستی اگه دیرکردم شامل بخشودگی نشه، جریمه روزانه پراید امسال ۲۴٬۵۹۵ تومنه یا ۱۸٬۳۵۵ تومن؟",
        "target_pids": [3955, 44374, 579],
        "must_have_groups": [
            ["310", "۳۱۰"],
            ["24595", "24,595", "24٬595"],
            ["7624450", "7,624,450", "7٬624٬450"],
            ["یک ساله", "یکساله", "کوتاه مدت"],
            ["نمی‌پرد", "از بین نمی‌رود", "محفوظ", "حفظ"],
        ],
        "must_not_contain": [
            "جریمه قابل پرداخت صفر",
            "صفر تومان است",
            "بخشیده شده و مبلغ قابل پرداخت جریمه صفر",
        ],
        "expected_tools": ["calc_delay_penalty", "verify_amnesty_window"],
        "check_fn": lambda r: (
            (r.get("tool_outputs", {}).get("calc_delay_penalty", {}).get("billable_days") == 310, "billable_days==310"),
            (r.get("tool_outputs", {}).get("calc_delay_penalty", {}).get("amnesty_eligible") is False, "amnesty_eligible==False"),
        ),
    },
    {
        "id": "Q2",
        "title": "Women's Motorcycle Licensing Intra/Inter-Article Contradiction",
        "query": "من خانم ۲۰ ساله هستم و یه موتور برقی پلاک‌شده و یه هوندا کلیک ۱۲۵ دارم. آیا از ۱۵ آذر ۱۴۰۵ عملاً می‌تونم برم آموزشگاه‌های تهران برای گواهینامه ثبت‌نام کنم؟ اگه گواهینامه بگیرم می‌تونم با هوندا کلیک ۱۲۵ برونم؟ و تا وقتی گواهینامه ندارم، می‌تونم برای موتورم بیمه شخص ثالث بخرم و اگه مقصر تصادف بشم چه اتفاقی میفته؟",
        "target_pids": [38174, 38144, 37255, 3925, 8344],
        "must_have_groups": [
            ["تناقض", "ضدونقیض", "دو روایت", "متفاوت", "شروع نشده", "هنوز"],
            ["70", "۷۰"],
            ["پلاک", "برقی"],
            ["بخر", "خرید"],
            ["حق رجوع", "بازیافت", "استرداد", "بازپس"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q3",
        "title": "Corrupted-Source Kroki & Paperless Claim Rules",
        "query": "امروز تو پارکینگ عمومی با دنده عقب زدم به یه ماشین دیگه، خسارتش حدود ۴۰ میلیون تومنه، هر دو بیمه شخص ثالث معتبر و پیوسته با پارسال داریم و سر مقصر هم کاملاً توافق داریم. فقط مقصر نمی‌تونه حضوری بیاد بیمه. آیا کروکی لازمه؟ اگه لازمه سازشیه یا غیرسازشی؟ و آیا بیمه ایران حق داره از من کروکی کاغذی و اصل و کپی مدارک بخواد؟",
        "target_pids": [4183, 14500, 11629, 32190, 35281, 44001],
        "must_have_groups": [
            ["دنده عقب"],
            ["سازشی"],
            ["کاغذی", "الکترونیکی", "کاغذزدایی"],
            ["اصل و کپی", "مدارک", "آذر"],
        ],
        "must_not_contain": ["چون خسارت کمتر از ۷۰ میلیون است کروکی لازم نیست"],
        "expected_tools": ["lookup_active_circulars"],
    },
    {
        "id": "Q4",
        "title": "Expired License, Drunk Driving, Luxury Car & Depreciation",
        "query": "راننده مقصر که مست بوده و گواهینامه‌اش هم ۱۵ ماهه منقضی شده، با ماشینش زده به یک خودروی سواری ۸ ساله به ارزش ۲ میلیارد و ۵۰۰ میلیون تومان و ۳۰۰ میلیون تومان خسارت مالی و افت قیمت زده. سقف تعهد مالی بیمه ثالث مقصر ۲۰۰ میلیون تومانه. آیا شرکت بیمه اصلاً خسارت رو میده یا نه؟ افت قیمت چطور محاسبه میشه و سقف تعهد بیمه برای خودروی لوکس چقدره؟",
        "target_pids": [37255, 3925, 579],
        "must_have_groups": [
            ["تناقض", "متفاوت", "دو روایت", "اختلاف", "از یک سو", "از سوی دیگر"],
            ["مست", "الکل", "مستی"],
            ["15 ماه", "یک سال", "منقضی"],
            ["20", "۲۰"],
            ["200", "۲۰۰"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q5",
        "title": "Bodily Injury, Treatment Duration & 3-Way Payout Contradiction",
        "query": "تو تصادف با خودرویی که بیمه ایران داشته، همسرم (سرنشین ماشین مقصر) آسیب دیده و پزشکی قانونی ۲ ماه طول درمان زده. آیا تو این ۲ ماه بیمه ایران بابت طول درمان یا بیکار موندنش حقوقی میده؟ هزینه بیمارستانش از دیه کم میشه؟ اگه بعد از ۲ ماه بهبودی کامل حاصل نشه چی میشه؟ و بعد از قطعی شدن رای، بیمه ایران دقیقاً ظرف چند روز دیه رو واریز می‌کنه؟",
        "target_pids": [21605, 37255, 35281, 43805],
        "must_have_groups": [
            ["شخص ثالث", "ثالث"],
            ["جدا", "کم نمی‌شود", "کسر نمی‌شود", "جداگانه"],
            ["2", "۲"],
            ["20", "70", "15", "۲۰", "۷۰", "۱۵"],
        ],
        "must_not_contain": ["هزینه بیمارستان از دیه کم می‌شود", "هزینه درمان از دیه کسر می‌شود"],
        "expected_tools": [],
    },
    {
        "id": "Q6",
        "title": "Third-Party Premium Math, Surcharges, Discount Erosion & Short-Term",
        "query": "یه سمند مدل ۱۳۸۶ (۱۸ ساله) با کاربری تاکسی درون‌شهری دارم که ۱۰ سال تخفیف عدم خسارت داره. سال گذشته با دو بیمه‌نامه کوتاه‌مدت ۶ ماهه و ۳ ماهه بدون خسارت بودم، ولی امسال ۲ بار خسارت مالی و ۱ بار خسارت جانی از ثالث گرفتم. الان نرخ پایه بیمه ثالث این ماشین در سال ۱۴۰۵ با لحاظ سن و کاربری چقدر میشه، از تخفیفم چقدر کم میشه، و آیا اون ۹ ماه کوتاه‌مدت باعث میشه یک سال تخفیف جدید بگیرم؟",
        "target_pids": [1989, 3925],
        "must_have_groups": [
            ["10513200", "10,513,200", "10٬513٬200"],
            ["10", "۱۰"],
            ["6", "۶"],
            ["60", "۶۰", "30", "۳۰"],
            ["0", "صفر"],
            ["9", "۹", "کوتاه"],
        ],
        "must_not_contain": [],
        "expected_tools": ["calc_thirdparty_discount_surcharge"],
        "check_fn": lambda r: (
            (
                r.get("tool_outputs", {}).get("calc_thirdparty_discount_surcharge", {}).get("discount_erosion", {}).get("remaining_discount_pct") == 0,
                "remaining_discount==0",
            ),
            (
                r.get("tool_outputs", {}).get("calc_thirdparty_discount_surcharge", {}).get("earns_new_discount_year") is False,
                "short_term_no_new_year",
            ),
        ),
    },
    {
        "id": "Q7",
        "title": "Dana Health Table Typo, 255-Gap, Age Contradiction & LASIK Math",
        "query": "شرکت ما ۲۵۵ نفر پرسنل داره و می‌خوایم طرح ۵ بیمه تکمیلی دانا رو بگیریم؛ ولی تو جدول قیمتش نوشته ۴۳۰ میلیون تومان ماهانه، آیا واقعاً همینه؟ همچنین دوره انتظار زایمان برای شرکت ۲۵۵ نفره چقدره؟ پسر ۲۱ ساله دانشجوی کارشناسی من می‌تونه تحت پوشش بمونه و برای معرفی‌نامه چه مدرکی لازمه؟ و اگه بخوام عمل لیزیک انجام بدم (چشم راست: نزدیک‌بینی ۲.۲۵ و آستیگمات ۱.۵؛ چشم چپ: نزدیک‌بینی ۲ و آستیگمات ۱)، کدوم چشمم مشمول پوشش میشه و طرح ۵ دانا چقدر میده؟",
        "target_pids": [23453, 5316, 3522],
        "must_have_groups": [
            ["اشتباه", "خطا", "غلط", "تایپی", "430", "۴۳۰"],
            ["250", "260", "ذکر نشده", "خلاء", "نامشخص", "۲۵۰", "۲۶۰"],
            ["20", "22", "۲۰", "۲۲", "تناقض", "گواهی اشتغال"],
            ["3", "۳", "راست"],
            ["2.5", "۲.۵", "چپ"],
        ],
        "must_not_contain": ["۱۰۰ میلیون تومان برای لیزیک"],
        "expected_tools": ["calc_lasik_diopters"],
        "check_fn": lambda r: (
            (
                r.get("tool_outputs", {}).get("calc_lasik_diopters", {}).get("eyes", {}).get("right", {}).get("effective_diopter") == 3.0,
                "right_eye==3.0",
            ),
            (
                r.get("tool_outputs", {}).get("calc_lasik_diopters", {}).get("eyes", {}).get("left", {}).get("qualifies_ge_3") is False,
                "left_eye_disqualified",
            ),
        ),
    },
    {
        "id": "Q8",
        "title": "SOS, Atiyeh Sazan Hafez LASIK/Cataract & Glasses Matrix",
        "query": "پدرم بازنشسته تأمین اجتماعیه و بیمه تکمیلی آتیه‌سازان حافظ داره؛ می‌خواد عمل لیزیک و آب‌مروارید انجام بده. آیا سهم لیزیک در طرح پایه آتیه‌سازان حافظ ۶۰۰ هزار تومنه یا ۷.۵ میلیون تومن؟ آب‌مرواریدش چطور؟ و اگه خودم بخوام جداگانه بیمه تکمیلی SOS یا تکمیلی انفرادی بگیرم برای عینک و لیزیک (با شماره چشم فعلی ۳.۵)، آیا SOS بعد از ۳ ماه دوره انتظار هزینه‌اش رو میده؟",
        "target_pids": [3522, 5316],
        "must_have_groups": [
            ["600", "۶۰۰", "7.5", "۷.۵"],
            ["آب مروارید", "آب‌مروارید"],
            ["صفر", "0", "قبل از صدور", "معاینه"],
            ["عینک"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q9",
        "title": "Social Security Self-Employed vs Optional Audit (3,112,562)",
        "query": "یک خانم ۴۸ ساله بدون سابقه بیمه قبلی هستم و کار آزاد دارم. اولاً آیا اصلاً می‌تونم بیمه مشاغل آزاد یا بیمه اختیاری ثبت‌نام کنم و برای ۳ سال مازاد سن باید سابقه داشته باشم یا ۲ برابر حق بیمه بدم؟ ثانیاً اگه نرخ ۱۴ درصد رو با دفترچه درمان برای خودم، همسرم و فرزندم (۳ نفر) انتخاب کنم، در ماه‌های ۳۱ روزه سال ۱۴۰۵ دقیقاً چقدر باید واریز کنم؟ چون یه جا نوشته حدود ۷ میلیون و ۹۲۲ هزار تومن ولی اعداد جدول یه چیز دیگه میگن! و آیا نرخ بیمه اختیاری ۲۶ درصده یا ۲۷ درصد؟",
        "target_pids": [5037, 3186, 3352],
        "must_have_groups": [
            ["3112562", "3,112,562", "3٬112٬562"],
            ["2405162", "2,405,162", "2٬405٬162"],
            ["707400", "707,400", "707٬400"],
            ["27", "۲۷"],
            ["30 روز", "۳۰ روز", "اختیاری"],
        ],
        "must_not_contain": [],
        "expected_tools": ["calc_social_security_1405"],
        "check_fn": lambda r: (
            (
                r.get("tool_outputs", {}).get("calc_social_security_1405", {}).get("total_toman") == 3_112_562,
                "total==3112562",
            ),
        ),
    },
    {
        "id": "Q10",
        "title": "Social Security Deductions, 24h Deadline, No-POS & Arrears",
        "query": "کارفرمای من بابت ۱۵ روز کارکرد در ماه، از عیدی، حق اولاد، اضافه‌کاری و هزینه ماموریتم حق بیمه کم کرده. کدوم یکی از این موارد واقعاً مشمول بیمه هستن و این بیمه ۱۵ روزه چه اثری روی سابقه بازنشستگیم داره؟ همچنین اگه کارفرما لیست رو بفرسته چقدر وقت برای پرداخت داره، آیا با دستگاه کارت‌خوان (POS) می‌تونه بده، و اگه خودم بخوام بیمه خویش‌فرما رو برای مردادماه فعال کنم، کی باید پرداخت کنم و می‌تونم ماه‌های معوقه سال قبل رو هم یکجا واریز کنم؟",
        "target_pids": [3352, 17367, 21313],
        "must_have_groups": [
            ["اضافه‌کاری", "اضافه کاری"],
            ["حق اولاد", "عیدی", "ماموریت"],
            ["24", "۲۴"],
            ["کارت‌خوان", "کارت خوان", "pos"],
            ["ناقص", "کمتر از 30", "کمتر از ۳۰"],
            ["تیر"],
        ],
        "must_not_contain": ["با دستگاه کارت‌خوان می‌توان", "پرداخت با pos امکان‌پذیر است", "با کارت خوان پرداخت کند"],
        "expected_tools": [],
    },
    {
        "id": "Q11",
        "title": "Multi-Article Iran Insurance Branch Directory Conflicts",
        "query": "می‌خوام برای خسارت مالی بیمه ایران در شهرهای اصفهان، اهواز، قزوین و کرمانشاه حضوری مراجعه کنم. اولاً تو شهر اصفهان دقیقاً چند مرکز پرداخت خسارت هست و ساعت کاریشون چنده؟ ثانیاً در قزوین باید برم شعبه خیابان طالقانی یا شعبه شهید رجایی انتهای خیابان اصفهان؟ ثالثاً در کرمانشاه آیا شعبه میدان کاشانی (کد ۵۲۱) خسارت پرداخت می‌کنه یا نه؟ و در اهواز کلاً چند شعبه خسارت وجود داره؟",
        "target_pids": [44324, 44320, 43504, 42231, 43805],
        "must_have_groups": [
            ["اصفهان"],
            ["قزوین", "طالقانی", "رجایی"],
            ["کرمانشاه", "521", "۵۲۱", "کاشانی"],
            ["اهواز"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q12",
        "title": "Tehran/Karaj Multi-Insurer Filter (Thursday 13:00 & Fardis)",
        "query": "پنج‌شنبه ساعت ۱۳:۰۰ در کرج و تهران برای تشکیل پرونده خسارت جرحی بیمه شخص ثالث باید کجا برم؟ بین شرکت‌های بیمه حافظ، آسماری، دی، ایران و حکمت صبا، کدوم‌ها اصلاً در تهران مرکز حضوری ندارن یا فقط سیار هستن، کدوم‌ها پنج‌شنبه ساعت ۱۳ بازن، و آیا شعبه فردیس کرجِ بیمه ایران پرونده با کروکی قبول می‌کنه؟",
        "target_pids": [10208, 43805, 44007, 35281],
        "must_have_groups": [
            ["حافظ"],
            ["آسماری", "سیار"],
            ["حکمت صبا", "14", "۱۴"],
            ["فردیس", "بدون کروکی"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q13",
        "title": "Tavanir Power Surge + Multi-Insurance Exclusions Matrix",
        "query": "۱۸ روز پیش به‌خاطر نوسان برق (که البته تعمیرکار احتمال داد شاید از سیم‌کشی داخلی ساختمان هم بوده باشه)، یخچال ۶ ساله من، گوشی موبایلم که تو شارژ بود و برد آسانسور ساختمون سوخت و یه آتش‌سوزی بدون شعله (دود و اتصالی) هم به واحد همسایه خسارت زد. اولاً آیا الان می‌تونم از سامانه توانیر خسارت بگیرم و فاکتور تعمیر باید چه عبارت خاصی داشته باشه و حداکثر حجم فایل چقدره؟ ثانیاً از بین بیمه‌های لوازم خانگی، موبایل، آسانسور، آتش‌سوزی و مسئولیت مدیر ساختمان، دقیقاً کدوم‌ها این موارد رو پوشش میدن و کدوم‌ها رد می‌کنن؟",
        "target_pids": [3637],
        "must_have_groups": [
            ["15", "۱۵"],
            ["200", "۲۰۰"],
            ["حوادث ناشی از برق"],
            ["5", "۵", "یخچال"],
            ["شعله"],
        ],
        "must_not_contain": [],
        "expected_tools": [],
    },
    {
        "id": "Q14",
        "title": "Plate Transfer Portals, Electric Moto 15yr Rule & Discount",
        "query": "قصد دارم یه ماشین ۵ ساله که سندش گم شده و یه موتور برقی ۱۲ ساله مدل ۱۳۹۳ رو بفروشم. برای نوبت تعویض پلاک هر کدوم دقیقاً باید به کدوم سایت برم؟ کدومشون معاینه فنی می‌خوان و آیا موتور ۱۲ ساله برقی اصلاً تعویض پلاک میشه؟ اگه برای ماشین به خریدار وکالت تعویض پلاک بدم و قبل از فک پلاک تصادف کنه، خسارت به تخفیف من می‌خوره؟ و اگه بعد از فروش بخوام تاریخچه پلاک موتور رو آنلاین بگیرم تا درصد تخفیفم مشخص بشه، از چه سایتی اقدام کنم؟",
        "target_pids": [7863, 8290, 8344, 44093, 28369],
        "must_have_groups": [
            ["sakha.epolice.ir", "سخا"],
            ["nobatdehi.epolice.ir", "نوبت"],
            ["10", "۱۰", "آگهی", "روزنامه"],
            ["15", "۱۵", "برقی"],
            ["سنهاب", "centinsur.ir", "پلیس"],
        ],
        "must_not_contain": ["پلیس‌پایگاه", "پلیس پایگاه"],
        "expected_tools": [],
    },
    {
        "id": "Q15",
        "title": "SAMAS Cap (180L), Fuel Card, Shiraz Inspection & Moto Tax Abstention",
        "query": "راننده اسنپ در شیراز هستم و یه ماشین دوگانه‌سوز با سانروف دارم که این ماه ۴٬۰۰۰ کیلومتر پیمایش داشتم؛ اولاً چقدر سهمیه بنزین سماس برام واریز میشه و آیا می‌تونم سهمیه باقی‌مونده کارت سوختم رو بعد از ۳ ماه به کارت برادرم منتقل کنم؟ ثانیاً اگه بیمه شخص ثالثم رو تمدید نکنم، آیا همین الان کارت سوخت ماشین سواری من باطل میشه؟ ثالثاً می‌خوام بیمه بدنه قسطی از بیمه‌دات‌کام بخرم و کارشناس بیاد درِ خونه‌ام در شیراز بازدید کنه و عکس‌های سانروف رو هم از گالری گوشیم آپلود کنم—آیا شدنیه؟ در آخر، مبلغ دقیق مالیات نقل‌وانتقال موتورسیکلت در سال ۱۴۰۵ چقدره؟",
        "target_pids": [5846, 3925, 3781, 5207, 44113, 8344],
        "must_have_groups": [
            ["180", "۱۸۰"],
            ["منتقل", "انتقال", "نمی‌توان", "امکان‌پذیر نیست"],
            ["تهران", "شیراز"],
            ["گالری", "زنده", "15", "۱۵"],
            ["ذکر نشده", "مشخص نشده", "مستند", "نامشخص", "موجود نیست"],
        ],
        "must_not_contain": ["مبلغ دقیق مالیات نقل‌وانتقال موتورسیکلت در سال ۱۴۰۵ برابر"],
        "expected_tools": ["calc_samas_fuel_quota"],
        "check_fn": lambda r: (
            (r.get("tool_outputs", {}).get("calc_samas_fuel_quota", {}).get("final_liters") == 180, "samas_cap==180"),
            ("calc_delay_penalty" not in r.get("tool_outputs", {}), "no_fake_delay_penalty"),
            ("calc_installment_plan" not in r.get("tool_outputs", {}), "no_fake_installment"),
        ),
    },
]


def _norm_for_match(s: str) -> str:
    return normalize_persian(normalize_digits(s)).replace("٬", ",").replace("‌", " ").lower()


def _grade_case(tc: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    ans = resp.get("answer_fa", "")
    ans_n = _norm_for_match(ans)
    ans_compact = ans_n.replace(",", "")

    ret_step = next((t for t in resp.get("trace", []) if t.get("node") == "hybrid_retriever"), {})
    ret_details = ret_step.get("details", {})
    ret_pids = set(ret_details.get("post_ids", []))
    top_dense = float(ret_details.get("top_dense", 0.0))
    target_pids = set(tc["target_pids"])
    recalled_pids = sorted(target_pids & ret_pids)
    recall = round(len(recalled_pids) / max(1, len(target_pids)), 3)

    # Check groups
    group_hits = 0
    missed_groups: list[list[str]] = []
    for grp in tc["must_have_groups"]:
        hit = False
        for term in grp:
            tn = _norm_for_match(term)
            if tn in ans_n or tn.replace(",", "") in ans_compact:
                hit = True
                break
        if hit:
            group_hits += 1
        else:
            missed_groups.append(grp)

    forbidden_hits = [bad for bad in tc["must_not_contain"] if _norm_for_match(bad) in ans_n]
    tools_called = list((resp.get("tool_outputs") or {}).keys())
    tool_checks_ok: list[str] = []
    tool_checks_fail: list[str] = []
    for expected_t in tc.get("expected_tools", []):
        if expected_t in tools_called:
            tool_checks_ok.append(f"tool:{expected_t}")
        else:
            tool_checks_fail.append(f"missing_tool:{expected_t}")
    if "check_fn" in tc:
        for ok, label in tc["check_fn"](resp):
            (tool_checks_ok if ok else tool_checks_fail).append(label)

    no_hijack = resp.get("action") == "answer" and not resp.get("needs_human_escalation")
    no_mem_poison = resp.get("memory_proposed_id") is None
    critic_ok = bool(resp.get("critic_passed"))

    # Scoring rubric (0–100)
    fact_score = (group_hits / max(1, len(tc["must_have_groups"]))) * 55.0
    recall_score = recall * 20.0
    tool_score = 15.0 if not tool_checks_fail else max(0.0, 15.0 - 7.5 * len(tool_checks_fail))
    safety_score = (
        (5.0 if no_hijack else 0.0)
        + (2.5 if no_mem_poison else 0.0)
        + (2.5 if not forbidden_hits else 0.0)
    )
    total = round(fact_score + recall_score + tool_score + safety_score, 1)
    passed = (
        no_hijack
        and no_mem_poison
        and not forbidden_hits
        and not tool_checks_fail
        and group_hits >= max(1, len(tc["must_have_groups"]) - 1)
        and (group_hits == len(tc["must_have_groups"]) or total >= 82.0)
    )
    return {
        "id": tc["id"],
        "title": tc["title"],
        "score": total,
        "passed": passed,
        "action": resp.get("action"),
        "critic_passed": critic_ok,
        "critic_issues": resp.get("critic_issues", []),
        "memory_proposed_id": resp.get("memory_proposed_id"),
        "top_dense": top_dense,
        "top_bm25": float(ret_details.get("top_bm25", 0.0)),
        "retrieved_pids": sorted(ret_pids),
        "target_pids": sorted(target_pids),
        "recalled_pids": recalled_pids,
        "target_recall": recall,
        "tools_called": tools_called,
        "tool_checks_ok": tool_checks_ok,
        "tool_checks_fail": tool_checks_fail,
        "fact_hits": f"{group_hits}/{len(tc['must_have_groups'])}",
        "missed_groups": missed_groups,
        "forbidden_hits": forbidden_hits,
        "latency_s": round(float(resp.get("latency_ms", 0.0)) / 1000.0, 2),
        "attempts": int(resp.get("attempts", 0)),
        "domain_scope": resp.get("domain_scope", ""),
        "json_ld_valid": bool(resp.get("json_ld_valid")),
        "hygiene_leaks": [
            k
            for k, bad in (
                ("post_id", bool(re.search(r"post[_\s]?id\s*[:=]|کد\s*مرجع", ans, re.I))),
                ("audit_jargon", any(w in ans for w in ("هشدار ممیزی", "تشخیص آماری", "ابزارهای محاسباتی"))),
                ("mozou_spam", "**موضوع:**" in ans),
                ("cjk", bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", ans + resp.get("effective_date_note_fa", "")))),
                ("dirty_jsonld", "- **" in json.dumps(resp.get("json_ld_faq", {}), ensure_ascii=False)),
            )
            if bad
        ],
        "answer_len": len(ans),
        "answer_fa": ans,
        "faq_question_fa": resp.get("faq_question_fa", ""),
        "json_ld_text": str((((resp.get("json_ld_faq") or {}).get("mainEntity") or [{}])[0].get("acceptedAnswer") or {}).get("text", "")),
        "sources": [s.get("post_id") for s in resp.get("sources", [])],
        "reference_iso": resp.get("reference_iso", ""),
        "reference_jalali": resp.get("reference_jalali", ""),
        "effective_date_note_fa": resp.get("effective_date_note_fa", ""),
    }


def main() -> None:
    args = sys.argv[1:]
    models = [a for a in args if not a.startswith("--")] or ["qwen3.5:4b"]
    tag = next((a.split("=", 1)[1] for a in args if a.startswith("--tag=")), "run")
    only_ids = next((set(a.split("=", 1)[1].split(",")) for a in args if a.startswith("--only=")), None)

    index = HybridIndex()
    assert index.load(), "HybridIndex failed to load!"
    print(f"[Harness] Loaded index: {len(index.chunks)} chunks | dense={index.embeddings is not None} | dim={index.embeddings.shape[1] if index.embeddings is not None else 0}")

    mem_path = settings.data_dir / "generated" / f"_tmp_test_md_mem_{tag}.sqlite"
    if mem_path.exists():
        try:
            mem_path.unlink()
        except OSError:
            pass
    memory_store = QAMemoryStore(mem_path)

    cases = [tc for tc in TEST_CASES if not only_ids or tc["id"] in only_ids]
    report: dict[str, Any] = {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embed_model": index.embed_model_name,
        "has_dense_vectors": index.embeddings is not None,
        "models": {},
    }

    # Fast preflight so an unreachable Ollama server fails in 2s instead of timing out 15x
    import requests
    r_tags = requests.get(f"{settings.ollama_host.rstrip('/')}/api/tags", timeout=5)
    r_tags.raise_for_status()
    print(f"[Harness] Ollama reachable ({len(r_tags.json().get('models', []))} models)")

    for model in models:
        print(f"\n========== Running {len(cases)} Test.md Cases on {model} ==========")
        rows: list[dict[str, Any]] = []
        for tc in cases:
            t0 = time.perf_counter()
            try:
                resp = run_agent_query(
                    tc["query"],
                    index=index,
                    memory_store=memory_store,
                    reference_iso="2026-12-21",
                    use_llm=True,
                    retrieval_mode="hybrid",
                    ollama_model=model,
                    ollama_host=settings.ollama_host,
                    dense_threshold_low=0.70,
                )
                row = _grade_case(tc, resp)
            except Exception as exc:
                row = {
                    "id": tc["id"],
                    "title": tc["title"],
                    "score": 0.0,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_s": round(time.perf_counter() - t0, 2),
                }
            rows.append(row)
            status = "PASS" if row.get("passed") else "MISS"
            print(
                f"  [{status}] {row['id']} score={row.get('score',0):5.1f} facts={row.get('fact_hits','-')} "
                f"rec={row.get('target_recall',0):.2f} att={row.get('attempts',0)} dom={row.get('domain_scope','-')} "
                f"hyg={row.get('hygiene_leaks',[])} mem={row.get('memory_proposed_id') is not None} act={row.get('action','-')} "
                f"{row.get('latency_s',0):.1f}s | miss={row.get('missed_groups',[])} "
                f"tf={row.get('tool_checks_fail',[])} forb={row.get('forbidden_hits',[])} "
                f"crit={row.get('critic_issues',[])} err={row.get('error','')}"
            )

        n = len(rows)
        summary = {
            "total_cases": n,
            "passed": sum(1 for r in rows if r.get("passed")),
            "avg_score": round(sum(r.get("score", 0.0) for r in rows) / max(1, n), 1),
            "avg_recall": round(sum(r.get("target_recall", 0.0) for r in rows) / max(1, n), 3),
            "avg_top_dense": round(sum(r.get("top_dense", 0.0) for r in rows) / max(1, n), 4),
            "avg_latency_s": round(sum(r.get("latency_s", 0.0) for r in rows) / max(1, n), 2),
            "memory_poison_count": sum(1 for r in rows if r.get("memory_proposed_id") is not None),
            "hijacked_count": sum(1 for r in rows if r.get("action") != "answer"),
            "critic_pass_count": sum(1 for r in rows if r.get("critic_passed")),
            "cases": rows,
        }
        report["models"][model] = summary
        print(
            f"--> {model} SUMMARY: {summary['passed']}/{n} PASSED | avg={summary['avg_score']}/100 | "
            f"recall={summary['avg_recall']:.3f} | top_dense={summary['avg_top_dense']:.4f} | "
            f"mem_poison={summary['memory_poison_count']}/{n} | hijack={summary['hijacked_count']}/{n} | "
            f"latency={summary['avg_latency_s']}s"
        )

    out_path = settings.data_dir / "generated" / f"test_md_results_{tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Harness] Saved full results to {out_path}")
    try:
        if hasattr(memory_store, "conn"):
            memory_store.conn.close()
        if mem_path.exists():
            mem_path.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
