# نقشهٔ عملیاتی بستن مانع‌های ارسال — rev7 → rev8 (IEEE TCC)

وضعیت (۱۰ دسامبر): سه اجرای ۳۰۰/۳۰۰ بیت‌برینز انجام شد — accuracy/conformal/latency بسته است؛ حلقه‌بسته/انرژی در service-rate=40 تباهی صفر شده‌اند و باید فقط inference با c=0.2 بازساخته شود (بخش ۵). **تا جدول‌های VI/VI-B/energy با اعداد غیرتباهی سه seed پر شوند، rev8 بسته نمی‌شود.**

---

## ۰) اصلاح فوری متن — محدودیت ۴ (همین حالا)

**پیدا کن** (بخش IX، محدودیت ۴، از «DLinear،» تا انتهای بند):

> DLinear, iTransformer, TFT, and DeepAR are measured only in the synthetic study, so the baseline set on the real trace is limited to LSTM-family forecasters, and the paper claims superiority only over these measured baselines.

**جایگزین:**

> DLinear is measured only in the controlled synthetic study under the equal protocol (Section VII: RMSE 53.69 with a native 80% interval at 62.5% coverage), while iTransformer, TFT, and DeepAR are surveyed in Section II but are not executed anywhere in this paper. The measured baseline set on the real trace is therefore limited to the LSTM-family forecasters, and the paper claims superiority only over the baselines it actually measures; equal-budget reruns of DLinear and one standard probabilistic baseline (DeepAR or TFT) on the real trace remain future work (Section X).

دو جملهٔ اول بند (trace ۳۰ روزه، val کوچک با 864 پنجره) دست‌نخورده می‌ماند. این متن دقیقاً با بخش X هم‌راستاست و هیچ ادعای اندازه‌گیریِ انجام‌نشده ندارد.

---

## ۱) مانع ۱ + ۲ — یک اجرای شبانه، هر دو

هر دو مانع از یک ریشه‌اند: مجموعهٔ رد واقعی قدیمی است (بودجهٔ ۳۰ در برابر ۳۰۰، دو seed نگه‌داشته‌شده، کالیبراسیون روی نیمهٔ اول خود آزمون).

**اجرای شبانه — سه seed با بودجهٔ برابر 300/300، patience=10:**

```powershell
python run_all.py --source bitbrains --data-dir "<مسیر>\fastStorage" --seed 42  --out-root outputs_bb_seed42  --epochs 300 --bench-epochs 300 --patience 10
python run_all.py --source bitbrains --data-dir "<مسیر>\fastStorage" --seed 123 --out-root outputs_bb_seed123 --epochs 300 --bench-epochs 300 --patience 10
python run_all.py --source bitbrains --data-dir "<مسیر>\fastStorage" --seed 777 --out-root outputs_bb_seed777 --epochs 300 --bench-epochs 300 --patience 10
```

این اجرا هم‌زمان:
- **مانع ۲ را می‌بندد**: همهٔ پایه‌ها (شامل DLinear که در benchmarks.py موجود است) با همان بودجهٔ 300/p10 بازآموزی می‌شوند و Table II روی رد واقعی mean±std سه seed می‌گیرد.
- **نیمی از مانع ۱ را می‌بندد**: artifact پیش‌بینی هر سه seed نگه داشته می‌شود (`revision/preds_test.npz` در هر out-root).
- اجراهای قدیمی outputs_seed7 و outputs_seed2026 برای مقاله منسوخ‌اند؛ جایی ارجاع ندهید.

**نیمهٔ دیگر مانع ۱ — کالیبراسیون conformal روی بازهٔ جدا از آزمون (ادغام شد و تست شد):**
نسخهٔ جدید revision_experiments.py از فایل محلی شما ساخته شد: کمّیِ conformal فقط روی residualهای **val** (864 پنجره) fit می‌شود و PICP/ECE روی **کل آزمون دست‌نخورده** گزارش می‌شود (کلیدهای جدید `conformal_val_fit` و `PICP_test_conformal_%` داخل calibration.json؛ ردیف‌های native دست‌نخورده می‌مانند). تست دودی: P80 آزمون برابر 81.5٪ در برابر هدف ۸۰٪. خروجی جدول: PICP50/80/90/95 و ECE سه seed با کالیبراسیون val → ادعای «guarantee out-of-test» قابل نوشتن.

**DeepAR (اضافه شد و تست شد):** benchmarks.py حالا `deepar` را در پیش‌فرض دارد — کدگذار LSTM + رمزگشای خودبازگشتی با NLL گاوسی؛ آموزش teacher-forcing، استنتاج rollout با میانگین خود مدل. `dlinear` هم به پیش‌فرض اضافه شده، پس run_all هر پنج پایه را با بودجهٔ برابر خودکار می‌آموزد. در تست دودی demo با فقط ۲ اپوک: DeepAR RMSE 55.38 و پوشش P90 برابر 89.2٪.

---

## ۲) مانع ۳ — واکنشی با همان ماشین روشن/خواب/خاموش (وصله آماده و تست‌شده)

کشف: شاخهٔ `mode == "reactive"` در energy_controller.py از اول همین ماشین سه‌حالته را دارد (خواب بعد از ۶ اسلات بیکاری، خاموش بعد از ۳۰، بیدارباش ۲ اسلاته + سقف فرکانس)، ولی لیست jobs هرگز آن را با قانون رپلیکای HPA جفت نکرده بود — همیشه با رپلیکای پیش‌بین. وصلهٔ اعمال‌شده در سندباکس (سه ویرایش؛ روی سورس محلی همین را بزنید):

1. **jobs:**
   - قدیم: `jobs = [("always-on", r_hpa_f), ("always-on-proactive", r_pro), ("reactive-consolidation", r_pro), ("proactive", r_pro)]`
   - جدید: `jobs = [("always-on", r_hpa_f), ("reactive-power-machine", r_hpa_f), ("always-on-proactive", r_pro), ("reactive-consolidation", r_pro), ("proactive", r_pro)]`
2. **سنجه‌های جدید در حلقهٔ خروجی:** `energy_ratio_vs_reactive_power_machine` و `violation_gap_pp_vs_reactive_power_machine` نسبت به `base_rpm/viol_rpm = results["reactive-power-machine"]`.
3. **شکل:** مارکر `("o", "tab:red")` برای `reactive-power-machine` در dict شکل.

تست دودی سندباکس (demo، ۵ سرور × ۴ رپلیکا، نویز سنتزی — **فقط اثبات سلامت کد، عدد مقاله نیست**): reactive-power-machine برابر 24.09 kWh با viol 15.8% در برابر proactive با 26.68 kWh و viol 0.8% → نسبت انرژی 1.107 و Δviol برابر −14.9pp؛ یعنی با ماشین برابر، اثر خالص پیش‌بینی به‌صورت «~۱۱٪ انرژی بیشتر در ازای ~۱۵pp نقض کمتر» بیرون می‌آید. روی رد واقعی و ناوگان 5×24 اعداد مقاله جایگزین می‌شود.

**فرمان اجرا پس از هر seed شبانه (بعد از اعمال وصله روی سورس محلی):**

```powershell
python energy_controller.py --data-dir outputs_bb_seed42\data --pred-file outputs_bb_seed42\revision\preds_test.npz --out-dir outputs_bb_seed42\energy --servers 5 --replicas-per-server 24 --seed 42
# مشابه برای seed123 و seed777
```

**به‌روزرسانی Table VI و متن VI-D:** ردیف جدید «Reactive HPA + same on/sleep/off machine» اضافه می‌شود؛ ادعای صرفه‌جویی دو لایه گزارش می‌شود — (الف) 40.4%±0.4% اثر ماشین توان (نسبت به always-on، بدون تغییر)، (ب) نسبت proactive به این ردیف جدید = اثر خالص پیش‌بینی با ماشین برابر. جمله‌های اصلاح‌شدهٔ «سهم ۳» و بخش VI-D همین قالب را دارند؛ فقط عدد (ب) جای «تقریباً خنثی» می‌نشیند.

---

## ۳) بستهٔ سردبیری

- **شکل‌ها:** همهٔ شکل‌ها با `\includegraphics` جاسازی شوند (فایل‌های `figs/fig_*.{pdf,png}` موجودند؛ `fig_energy.png` بعد از اجرای انرژی بازتولید می‌شود). هیچ باکسِ مسیر متنی باقی نماند. بالای preamبل: `\graphicspath{{figs/}}`.
- **نویسندگان:** تنها موردی که از من برنمی‌آید — نام/وابستگی/ایمیل را بدهید تا جای‌نگهدار حذف شود.
- **جاروب ۵۰٪ و ۷۰٪:** پس از آمدن خروجی بیت‌برینز، closed-loop grid در مقیاس بار 0.5 و 0.7 اجرا شود (همان اسکریپت جاروب محلی که 3.5±0.3× و 17/27 را داد). اگر فلگ مقیاس بار در آن اسکریپت نیست، نامش را بگویید تا پارامتریکش کنم.
- **آشتی ۱٫۶۶٪ با تیتر ۱٫۹٪:** حل شد — نسخهٔ جدید revision_experiments.py در هر اجرا `boot_axis.json` را با همان checkpoint همان اجرا می‌سازد (b∈{0,1,2} برای ۱گامی/۱۲گامی/HPA؛ checkpoint-matched از پیش‌ساخته)، پس عدد boot از اجرای عنوان می‌آید و جملهٔ «checkpoint-matched» از Limitations حذف می‌شود.

---

## ۴) نگاشت مانع → محل در rev8

| مانع | جدول/بخش rev8 | نتیجهٔ قابل‌ادعا |
|---|---|---|
| ۱ | VI-B + جدول کالیبراسیون | PICP/ECE سه seed، کالیبراسیون روی val، ضمانت out-of-test |
| ۲ | Table II و VII | mean±std سه seed با بودجهٔ برابر + ردیف DLinear و DeepAR روی رد واقعی |
| ۳ | Table VI و VI-D | تجزیهٔ صادقانه: اثر ماشین توان (40.4%) جدا از اثر پیش‌بینی (proactive vs reactive-power-machine) |
| متن | IX محدودیت ۴ | جملهٔ جایگزین بخش ۰ همین فایل |
| سردبیری | همه | شکل جاسازی‌شده، نویسنده واقعی، جاروب ۵۰/۷۰، اعداد هم‌checkpoint |

## ۵) دستور کار گام‌به‌گام — نسخهٔ ۱۰ دسامبر، به‌روز پس از rerun موفق seed7 در c=0.2

وضعیت اجراها: بیت‌برینز واقعی، ۱۲۵۰ VM، ۳۰ روز، F=5، ۸۶۴۰ اسلات، d-model 64، بودجهٔ 300/p10 با early-stop (۵۱–۵۹ اپوک)؛ seed واقعاً وارد آموزش شد.
- **بسته‌شده:** Table II (بودجهٔ برابر، DLinear+DeepAR)، کالیبراسیون conformal روی val، latency (تصمیم سرتاسری ~3ms CPU).
- **seed7 در c=0.2 سبز و نهایی شد:** اوراکل 0%/1886؛ HPA-0.85 8.58%/1875؛ HPA با θ*=0.70 واقعاً تنظیم‌شده روی val 2.69%/2229؛ mean-only 3.46%/2493؛ k=1 صفر/3409؛ پیشنهادی 1-گامی صفر/3736 و 12-گامی صفر/4110. انرژی: proactive هم‌سطح امنیتِ reactive-consolidation (صفر) با 15.5٪ انرژی کمتر (18.01 vs 21.30 kWh) و حذف کامل 8.58pp نقضِ reactive-power-machine با 32٪ انرژی بیشتر؛ 90.9٪ صرفه‌جویی نسبت به always-on. تأخیر 3.06ms.
- **تغییر روایت برای rev8:** در trace جدید، پیشنهادی در کف k=z_eps امن‌تر است ولی گران‌تر از HPA تنظیم‌شده (+67.6٪ یک‌گامی)؛ ادعای «امن‌تر و ارزان‌تر» rev7 جایگزین می‌شود با «بیمهٔ صفر-نقض» + اثر پیش‌بینی در انرژی و تفکیک پیش‌بین‌ها (LSTM/BiLSTM 1.28٪ نقض).

ابزارهای آمادهٔ سندباکس: `run_remaining.ps1` (اجرا + انرژی + پوشهٔ handoff خودکار)، `aggregate_seeds.py` (تجمیع mean±std — ریاضیات با فیکسچر تأیید شد)، `revision_experiments.py` (θ-tuning واقعی).

1. `revision_experiments.py` و `run_remaining.ps1` را از سندباکس کپی کنید (کنار بقیهٔ فایل‌ها).
2. seed2026 (checkpoint موجود — فقط inference، ~۲ دقیقه):
   `powershell -ExecutionPolicy Bypass -File .\run_remaining.ps1 -Seeds 2026`
3. seed سوم (اگر از قبل اجرا نشده — آموزش کامل، شب بگذارید):
   `powershell -ExecutionPolicy Bypass -File .\run_remaining.ps1 -NewSeeds 42`
   (اگر seed سوم با نام دیگری از قبل کامل شده، فقط نامش را به -Seeds بدهید.)
4. اپلود پوشه‌های `handoff_seed*` (۸ فایل کوچک × هر seed: benchmark_table.csv، calibration.json، closedloop.json، boot_axis.json، latency_full.json، controller_results.json، summary.json، data_summary.json) — فایل، نه paste.
5. sanity قبلی (c=0.2 درست بود)؛ اگر برای seed دیگری لازم شد: همه صفر → c=0.1، همه ~۱۰۰٪ → c=0.3.
6. من: اجرای aggregate_seeds.py روی فایل‌های واقعی → mean±std سه seed → بازنویسی Table II/VI/VI-B/energy/latency/record + محدودیت ۳/۴ + سهم ۳ + VI-D + انتزال/مقدمه با روایت جدید، جاسازی شکل‌ها، rev8 نهایی PDF+DOCX؛ تنها قلم باز نام نویسندگان است.
