# Perceptron & Linear SVM — ML Assignment 2 (Part A)

[English](#english) | [فارسی](#فارسی)

---

## English

Part A of the second assignment of the *Fundamentals of Machine Learning* course at Shahid Beheshti University (Fall 1405).

The notebook [`ML-Perception-SVM.ipynb`](ML-Perception-SVM.ipynb) covers four things:

1. **Leakage-free preprocessing:** a synthetic, linearly separable 2-D dataset with a stratified train/test split, and a `StandardScaler` fitted on the training set only.
2. **Perceptron from scratch:** implemented with NumPy only, keeping *online mistakes* and *end-of-epoch errors* as separate counts.
3. **Contradictory labels:** two training samples are duplicated with flipped labels. This shows why the perceptron never converges on that data and why its error grows far beyond those two samples.
4. **Soft-margin linear SVM:** `SVC(kernel="linear")` with `C ∈ {0.01, 1, 100}`, trained with and without three fixed outliers. The models are compared through half-margin, mean slack and the number of support vectors, not just test accuracy.

All questions are answered inside the notebook, in both English and Persian.

### Key results

| Experiment | Result |
|---|---|
| Perceptron, clean data | Converges in 1 epoch (4 updates); train and test accuracy = 1.0 |
| Perceptron, 2 contradictory samples | Never converges (50 epochs, 202 updates); train ≈ 0.41, test = 0.40 |
| Linear SVM, all 6 settings | Test accuracy = 1.0 for every `C`, with and without outliers |
| Linear SVM, effect of `C` | Larger `C` gives a narrower margin, less slack and fewer support vectors (clean data: 116 → 5 → 3) |

### Run

```bash
pip install -r requirements.txt
jupyter notebook ML-Perception-SVM.ipynb
```

All data is generated inside the notebook (seed `42`), so no external files are needed.

---

## فارسی

[English](#english)

بخش الف از تمرین دوم درس *مبانی یادگیری ماشین* در دانشگاه شهید بهشتی (نیمسال اول ۱۴۰۵).

نوت‌بوک [`ML-Perception-SVM.ipynb`](ML-Perception-SVM.ipynb) چهار موضوع را پوشش می‌دهد:

۱. **پیش‌پردازش بدون نشت داده:** یک داده‌ی مصنوعی دوبعدی و جداپذیر خطی، با تقسیم طبقه‌بندی‌شده‌ی آموزش و آزمون و یک `StandardScaler` که فقط روی آموزش برازش می‌شود.

۲. **پرسپترون از صفر:** فقط با NumPy پیاده‌سازی شده و *اشتباه‌های حین دور* و *خطاهای پایان دور* را جداگانه می‌شمارد.

۳. **برچسب‌های متناقض:** دو نمونه‌ی آموزش با برچسب برعکس تکرار می‌شوند. این آزمایش نشان می‌دهد چرا پرسپترون روی این داده هیچ‌وقت همگرا نمی‌شود و چرا خطایش خیلی بیشتر از همان دو نمونه می‌شود.

۴. **SVM خطی با حاشیه‌ی نرم:** `SVC(kernel="linear")` با `C ∈ {0.01, 1, 100}`، با و بدون سه نقطه‌ی پرت ثابت. مدل‌ها با نصف حاشیه، میانگین متغیر کمکی و تعداد بردارهای پشتیبان مقایسه می‌شوند، نه فقط با دقت آزمون.

پاسخ همه‌ی سوال‌ها داخل نوت‌بوک، به دو زبان انگلیسی و فارسی، آمده است.

### نتایج اصلی

| آزمایش | نتیجه |
|---|---|
| پرسپترون، داده‌ی بدون تناقض | همگرایی در ۱ دور (۴ به‌روزرسانی)؛ دقت آموزش و آزمون = ۱ |
| پرسپترون، ۲ نمونه‌ی متناقض | هرگز همگرا نمی‌شود (۵۰ دور، ۲۰۲ به‌روزرسانی)؛ دقت آموزش ≈ ۰٫۴۱، آزمون = ۰٫۴۰ |
| SVM خطی، هر ۶ حالت | دقت آزمون برای همه‌ی `C`ها، با و بدون نقاط پرت = ۱ |
| SVM خطی، اثر `C` | با `C` بزرگ‌تر حاشیه باریک‌تر، متغیر کمکی کمتر و بردارهای پشتیبان کمتر می‌شوند (داده‌ی بدون پرت: ۱۱۶ ← ۵ ← ۳) |

### اجرا

```bash
pip install -r requirements.txt
jupyter notebook ML-Perception-SVM.ipynb
```

همه‌ی داده‌ها داخل نوت‌بوک ساخته می‌شوند (بذر `42`) و فایل خارجی لازم نیست.
