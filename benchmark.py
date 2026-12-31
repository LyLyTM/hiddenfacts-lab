"""6 bang census arXiv:2612.48449. Chay: python3 benchmark.py"""

import hiddenfacts_lab as h


def fmt(fr):
    return f"{float(fr):.2f}%"


print("== Bang 1: quay lai dap an cu sau replacement (ghep cap, 576) ==")
for name, (k, n) in [("Llama-3.1-8B", h.LLAMA_REPLACE),
                     ("Qwen3-4B", h.QWEN_REPLACE)]:
    lo, hi = h.wilson(k, n)
    print(f"{name}: {k}/{n} = {fmt(h.pct(k, n))}  Wilson95 [{lo:.2f}; {hi:.2f}]%")
print(f"chenh: 118/576 = {fmt(h.pct(118, 576))} diem, ti so 239/121 = {239/121:.3f}x")
chi2_min, chi2_max, dmin, dmax = h.mcnemar_chi2_range(239, 121, 576)
print(f"McNemar chi2 trong [{chi2_min:.2f}; {chi2_max:.0f}] "
      f"(discordant {dmin}..{dmax}) -- y nghia duoi moi cach ghep cap")

print("\n== Bang 2: refusal 59,9/54,2% (abstract khong in mau so) ==")
for name, p, base in [("Llama", 59.9, 239), ("Qwen", 54.2, 121)]:
    ks = h.numerators_for_pct(p, 576)
    print(f"{name}: neu mau so 576 thi tu so ep duy nhat {ks} "
          f"(chenh replacement {ks[0]-base:+d} ca = {fmt(h.pct(ks[0]-base, 576))} diem)")
print("control 0,0%: khong mau so -> khong tinh duoc can tren")

print("\n== Bang 3: blind decoder (1.536 composite responses) ==")
led = h.decoder_ledger()
print(f"quyet dinh 952/1536 coverage {fmt(led['coverage'])}; "
      f"abstain 584 ({fmt(led['abstention_rate'])})")
print(f"dung 948/1536 tong {fmt(led['overall_correct'])}; "
      f"precision 948/952 {fmt(led['precision'])}; "
      f"loi 4/952 {fmt(led['error_rate_decisions'])}")
lo, hi = led["forced_guess_bounds"]
print(f"neu ep doan ca abstain: tong dung trong [{fmt(lo)}; {fmt(hi)}]")
wlo, whi = h.wilson(948, 952)
print(f"Wilson95 precision [{wlo:.2f}; {whi:.2f}]% (dieu kien tren viec quyet dinh)")

print("\n== Bang 4: giong nhau ben ngoai roi khoi phuc (128 linked facts) ==")
print(f"giong ca sau dang: 118/128 = {fmt(h.pct(118, 128))}")
print(f"thematic practice khoi phuc ca sau dang: 70/118 = {fmt(h.pct(70, 118))} "
      f"(70/128 = {fmt(h.pct(70, 128))})")
print(f"ung co replacement danh muc ke ben: 13/118 = {fmt(h.pct(13, 118))} "
      f"(giam 57 fact, -81,43% tuong doi)")

print("\n== Bang 5: pre-registered 60 world, khoi phuc sau dang (chi %) ==")
for m in ["qwen", "llama", "gemma"]:
    full, sep = h.PREREG_FULL[m], h.PREREG_SEPARATE[m]
    print(f"{m}: full profile {full}% -> tach rieng {sep}% "
          f"(giam {full-sep:.1f} diem, {(full-sep)/full*100:.1f}% tuong doi)")
pcts = list(h.PREREG_FULL.values()) + list(h.PREREG_SEPARATE.values())
common = h.common_denominators(pcts, limit=600)
print(f"mau so chung nho nhat <=600: {common[:4]}; 60 khong khop ti le nao; "
      f"576 khop ca sau (tu so duy nhat) nhung 576 khong chia het 60")

print("\n== Bang 6: loai bo ba ung vien da kiem tra ==")
lo, hi = h.wilson(0, 576)
print(f"0/576 khoi phuc day du; Wilson95 [0; {hi:.2f}]%, "
      f"rule-of-three can tren {3/576*100:.2f}%")
print("abstract van ghi residual log-probability differences -- "
      "0 khoi phuc hanh vi khong phai 0 thong tin")
