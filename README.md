# TribesWorld — Çok Ajanlı Pekiştirmeli Öğrenmeyle Kabile Hayatta Kalma Simülasyonu

İki kabilenin bölgesel kaynaklar için rekabet ettiği, ajanların (küçük sinir
ağları, **LLM yok**) hayatta kalmayı, kaynak yönetimini ve takım davranışını
**deneyimden öğrendiği** bir simülasyon. Sıfırdan PyTorch: MAPPO (CTDE),
vektörize eğitim (GPU), 2D çok-ortam izleyici.

![TribesWorld](assets/tribes_frame.png)

## Dünya

```
[ ev-0 (kıt) | merkez (zengin, çekişmeli) | ev-1 (kıt) ]
```

- **2 kabile × 4 ajan.** Her kabile kendi ev şeridinde doğar; ev kaynakları
  tek başına kabileyi besleyemez → merkeze çıkmak zorunludur → kabileler
  arası temas kaçınılmazdır.
- **Lojistik kaynak yenilenmesi:** stok azaldıkça yavaşlar, tükenirse
  **kalıcı çöker** (tragedy of the commons dinamiği).
- **Karışık ödül:** `r = α·bireysel + (1−α)·kabile ortalaması` — α tek
  parametreyle bencillik/takım dengesini kurar.
- **İnşa:** ajanlar 4 yönde duvar kurup yıkabilir. Duvar takım-geçirgendir
  (kendi takımın geçer, düşman geçemez), enerji bedellidir ve zamanla çürür.
- Ajan başına kısıtlı görüş (5×5 pencere), 46k parametrelik paylaşımlı beyin.

## Temel sonuçlar

| (100+ iter, 32 paralel ortam) | **α=1.0 bencil** | **α=0.3 takım** |
|---|---|---|
| Ortalama ödül | −56 | **+30…+42** |
| Açlık oranı | %69 | **%5–16** |
| Merkez stoğu | 0.8 (çöktü) | 4.5–6.5 (sürdürülebilir) |
| Düşman teması | 0.45 → **3.7 (tırmanıyor)** | ~0.7 (sabit) |

- **Takım ödülü trajediyi çözer; bencillik çökertir.** Aynı dünya, tek
  parametre farkı, iki zıt kader.
- **Kıtlık çatışma üretir:** bencil koşuda kaynak tükendikçe düşman teması
  8× artar — savaş mekaniği olmadan, kendiliğinden.
- **Yıkılamayan duvar silaha dönüşür:** yıkma eylemi olmadan duvarlar
  karşılıklı sabotaj dengesine kilitlenir; yıkma (counter-play) eklenince
  ajanlar duvarın maliyetini öğrenip kullanımını kendileri kısar.

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CUDA'lı PyTorch varsa eğitim `--device auto` ile GPU'yu kendisi seçer; yoksa
CPU'da da çalışır.

## Eğitim

```bash
# takım-ağırlıklı kabileler (önerilen başlangıç)
python3 -m src.marl.train_tribes --envs 32 --alpha 0.3 --device auto --save logs/ckpt_tribes.pt

# bencil temel çizgi (çöküşü gör)
python3 -m src.marl.train_tribes --envs 32 --alpha 1.0

# inşa ablasyonu
python3 -m src.marl.train_tribes --envs 32 --alpha 0.3 --no-build
```

Eğitim tablosu canlı metrik basar: merkez/ev stokları, açlık yüzdesi,
kabileler arası temas, duvar sayısı ve eylem entropisi.

## 2D izleyici (birçok ortam aynı anda)

Eğitim ve görselleştirme ayrıdır: eğitim tam hızda koşar; izleyici kaydedilen
checkpoint'i yükleyip M paralel ortamı panel ızgarasında oynatır.

```bash
python3 -m src.marl.render_tribes --ckpt logs/ckpt_tribes.pt --panels 16 --live
python3 -m src.marl.render_tribes --ckpt logs/ckpt_tribes.pt --panels 16 --gif logs/tribes.gif
```

Görsel sözlük: soluk mavi/kırmızı zemin = kabile evleri, yeşil kare = yiyecek,
mavi/kırmızı daire = ajanlar, koyu kareler = duvarlar, turuncu çizgi =
kabileler arası temas, daire üstü çubuk = enerji.

## Mimari

```
src/marl/
├── envs/
│   ├── grid.py          # ortak ızgara yardımcıları (eylem semantiği tek yerde)
│   ├── tribes.py        # dünya: bölgeler, lojistik kaynak, inşa, karışık ödül
│   └── vec_env.py       # generic M-paralel sarmalayıcı (otomatik reset, faz kaydırma)
├── networks.py          # CTDE aktör-kritik (paylaşımlı politika + merkezî kritik)
├── vec_mappo.py         # vektörize MAPPO trainer (GAE + kırpılmış PPO)
├── utils.py             # GAE, PPO clip kaybı, seed, metrik yardımcıları
├── checkpoint.py        # kaydet/yükle (ortam config'i gömülü)
├── render_common.py     # panel-ızgara izleyici iskeleti (frame/gif/live)
├── render_tribes.py     # TribesWorld izleyicisi
└── train_tribes.py      # eğitim girişi
```

Teknik notlar:

- **CTDE** (merkezî eğitim, dağıtık yürütme): aktör yalnız yerel gözlemi,
  kritik küresel durumu görür — çok ajanlı kararsızlığı bastırır.
- **Parameter sharing:** tüm ajanlar tek beyni paylaşır, ayrı deneyim yaşar.
- **Vektörize eğitim:** M paralel ortam tek batch'te → RTX 4050'de 100
  iterasyon ≈ 2 dakika; checkpoint'ler ortam config'iyle birlikte saklanır,
  izleyici eğitimdeki dinamiklerle birebir oynatır.

## Referanslar

- Schulman et al. 2017 — PPO · Lowe et al. 2017 — MADDPG/CTDE (merkezî kritik)
- Leibo et al. 2017 — sequential social dilemmas
- Hardin 1968 — tragedy of the commons

> Not: Bu depo daha önce LLM-tabanlı bir simülasyon iskeletiydi; 2026-06-10'da
> sıfırdan-RL yönüne pivot edildi. Eski proje dosyaları depo dışında tutulur
> (bkz. `.gitignore`).
