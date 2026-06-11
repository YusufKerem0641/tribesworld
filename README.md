# Emergent Survival — Çok Ajanlı RL ile İşbirliği, Takas ve Dilin Doğuşu

Küçük sinir ağlarının (≈46k parametre, **LLM yok**) hayatta kalma baskısı altında
işbirliğini, pazarlığı ve iletişimi **deneyimden öğrendiği** bir araştırma kod tabanı.
Her şey sıfırdan PyTorch: PPO, çok ajanlı CTDE (MAPPO), vektörize ortamlar,
iletişim kanalları ve 2D izleyiciler.

Proje bir deney zinciri olarak ilerliyor; her ortam bir önceki deneyin
cevapsız bıraktığı soruyu test ediyor.

## Bulgular zinciri (özet)

| Faz | Ortam | Soru | Sonuç |
|---|---|---|---|
| 1 | `survival` | Tek ajan RL ile hayatta kalmayı öğrenir mi? | ✅ Bölüm uzunluğu 122→200 (tavan) |
| 2 | `commons` | Paylaşılan tükenebilir kaynakta ne olur? | 2 ajan sürdürür; **5 ajan kaynağı çökertir** — tragedy of the commons sıfırdan öğrenildi |
| 3 | `commons` + mesaj | Konuşma kanalı çöküşü önler mi? | ❌ **Cheap talk**: bencil ortamda semboller anlama bağlanmadı (mesaj entropisi ln V'de sabit) |
| 3b | `trade` | Takas (karşılıklı kazanç) dili doğurur mu? | ❌ Takas öğrenildi ama bilgi darboğazı yoktu → dil yine yok |
| 3d | `trade` + teklif | Takas miktarını ajan belirlerse? | **Cimrileşme sarmalı**: teklif 2.5→0.6 (race to the bottom) |
| 3e | `nego_trade` | Çok turlu müzakere + itibar hafızası kurtarır mı? | ✅ **Müzakere protokolü sarmalı çözdü** (teklif ~2.3 kararlı, açlık %2.5); itibar marjinal — çözüm öğrenme değil **mekanizma tasarımı** |
| A | `tribes` | İki kabile + bölgesel rekabette takım ödülü ne yapar? | **α=1 bencil çöker** (açlık %69, kıtlık temas/çatışmayı 8× artırır); **α=0.3 takım sürdürür** (açlık %5-16, pozitif ödül) |

Emergent dil için damıtılan reçete: **(a)** dürüst sinyal kârlı olmalı,
**(b)** bilgi gizli ve başka yoldan pahalı olmalı, **(c)** iletişim *zorunlu*
olmalı — iletişimsiz iyi politika varsa ajanlar onu bulur, konuşmaz.
Üç koşul ilk kez TribesWorld + takım-içi kanal (Faz C, yol haritası) ile
aynı anda sağlanacak.

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CUDA'lı bir PyTorch kuruluysa eğitim `--device auto` ile GPU'yu kendisi seçer;
yoksa CPU'da da çalışır (küçük ağlar — tek-ortam işlerde CPU zaten daha hızlı).

## Hızlı başlangıç

```bash
# Faz 1 — tek ajan sağlık kontrolü (CPU'da dakikalar)
python3 -m src.marl.train_phase1

# Faz 2 — commons trajedisi: 2 ajan sürdürür, 5 ajan çöker
python3 -m src.marl.train_phase2 --agents 5

# Faz 3 — iletişim ablasyonu (cheap talk'ı kendin gör)
python3 -m src.marl.train_phase3_vec --envs 32 --comm
python3 -m src.marl.train_phase3_vec --envs 32 --no-comm

# Müzakere + itibar (cimrileşme sarmalının çözümü)
python3 -m src.marl.train_nego --envs 32 --device auto --save logs/ckpt_nego.pt

# Kabileler (Empire-lite Faz A): bencil vs takım ödülü
python3 -m src.marl.train_tribes --envs 32 --alpha 1.0
python3 -m src.marl.train_tribes --envs 32 --alpha 0.3 --save logs/ckpt_tribes.pt
```

## 2D izleyici (birçok ortam aynı anda)

Eğitim ve görselleştirme ayrıdır: eğitim tam hızda koşar, izleyici kaydedilen
checkpoint'i yükleyip M paralel ortamı panel ızgarasında oynatır.

```bash
python3 -m src.marl.render_tribes --ckpt logs/ckpt_tribes.pt --panels 16 --live
python3 -m src.marl.render_nego   --ckpt logs/ckpt_nego.pt   --panels 16 --gif logs/nego.gif
```

| Kabileler (α=0.3, sürdürülebilir) | Müzakere ajanları |
|---|---|
| ![tribes](assets/tribes_frame.png) | ![nego](assets/nego_frame.png) |

## Mimari

```
src/marl/
├── envs/
│   ├── grid.py          # ortak ızgara yardımcıları (eylem semantiği tek yerde)
│   ├── survival.py      # Faz 1: tek ajan
│   ├── commons.py       # Faz 2/3: tükenebilir ortak kaynak (lojistik yenilenme)
│   ├── trade.py         # R-kaynak takas dünyası (uzmanlaşma + gizli envanter)
│   ├── nego_trade.py    # çok turlu pazarlık + itibar (TradeWorldEnv alt sınıfı)
│   ├── tribes.py        # 2 kabile, bölgesel rekabet, karışık ödül (α)
│   └── vec_env.py       # generic M-paralel sarmalayıcı (DummyVecEnv tarzı)
├── networks.py          # ActorCritic / CTDE / iki-başlı (mesaj|teklif) ağlar
├── ppo.py, mappo.py     # tek-ortam trainer'lar (faz tarihçesi)
├── comm_mappo.py        # tek-ortam + mesaj kanalı (RIAL tarzı)
├── vec_comm_mappo.py    # birleşik vektörize trainer: mode="message"|"offer"
├── utils.py             # GAE, PPO clip kaybı, seed, sembol entropisi
├── checkpoint.py        # kaydet/yükle (env config'i ile birlikte)
├── render_common.py     # panel-ızgara izleyici iskeleti (frame/gif/live)
└── train_*.py           # faz başına eğitim girişleri
```

Teknik notlar:

- **CTDE** (merkezî eğitim, dağıtık yürütme): aktör yalnız yerel gözlemi görür,
  kritik küresel durumu — çok ajanlı kararsızlığı bastırır (MAPPO).
- **Parameter sharing**: tüm ajanlar tek beyni paylaşır, ayrı deneyim yaşar.
- **Vektörize eğitim**: M paralel ortam tek batch'te → GPU verimli
  (ölçüm: tek-ortam CPU ~5.5k geçiş/sn → 128-ortam GPU ~42.5k, ~7.7×).
- İletişim kanalı politika gradyanıyla öğrenilir (RIAL); mesaj entropisi
  dilin oluşup oluşmadığının ölçüsüdür (ln V'de sabit = babıldama).

## Yol haritası (Empire-lite)

- **Faz B — İnşa:** depo/duvar eylemleri; kendiliğinden istihkâm?
- **Faz C — Takım-içi iletişim:** üç dil koşulu ilk kez bir arada — mesaj
  entropisi ilk kez düşecek mi? (takım-maskeli augment gerektirir)
- **Faz D — Nüfus/üreme:** iyi beslenen çoğalır; evrimsel seçilim katmanı.
- **Faz E — pygame:** sprite'lı gerçek oyun görünümü + tanrı modu.
- Savaş mekaniği bilerek ertelendi: öğrenme sinyalini domine ediyor.

## Referanslar

- Schulman et al. 2017 — PPO · Lowe et al. 2017 — MADDPG/CTDE
- Foerster et al. 2016 — RIAL/DIAL · Mordatch & Abbeel 2018 — emergent grounded language
- Lazaridou et al. 2017 — referential games · Leibo et al. 2017 — sequential social dilemmas

> Not: Bu depo daha önce LLM-tabanlı bir sığınak simülasyonu iskeletiydi;
> 2026-06-10'da emergent-communication MARL yönüne pivot edildi. Eski proje
> dosyaları depo dışında tutulur (bkz. `.gitignore`).
