# Sığınak Simülasyonu

5 yapay zekâ ajanının kıyamet sonrası bir sığınakta hayatta kalmaya çalıştığı, kullanıcının "tanrı modu"yla olay tetikleyebildiği, Türkçe arayüzlü dramatik simülasyon. Yerel LLM (Ollama + Llama 3.1 8B) ile çalışır.

## Mimari özet

- **LLM motoru:** Tamamen İngilizce çalışır (Llama 3.1 8B / Qwen 2.5 7B yedek).
- **Çeviri:** NLLB-200 distilled-600M (CPU), karakter isimleri korunur.
- **Tick tabanlı:** 1 tick = 4 sim saati, oturum ~10-15 tick.
- **Karakterler:** Mehmet, Ayşe, Zeynep, Can, Ali (5 AI ajan).
- **Kullanıcı rolü:** Tanrı modu — olay tetikleyici, karakter oynamaz.

## Temel referanslar

- [GovSim](https://github.com/giorgiopiatti/GovSim) (NeurIPS 2024) — temel ajan mimarisi
- [Generative Agents](https://arxiv.org/abs/2304.03442) (Stanford 2023) — hafıza/reflection/planning

## Donanım gereksinimleri

- GPU: 6 GB+ VRAM (RTX 4050 üstü)
- RAM: 16 GB+
- Disk: ~15 GB (modeller dahil)
- OS: Linux/WSL2

## Kurulum

Aşağıdaki adımlar `DECISIONS.md` ile birlikte takip edilmeli.

```bash
# 1. Ollama (manuel, sudo ister)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Modeller
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull qwen2.5:7b-instruct

# 3. Python ortamı
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

İskelet aşamasında çalıştırılacak bir şey yok. İlk smoke test `src/llm/ollama_client.py` tamamlanınca eklenecek.

## Klasör yapısı

```
src/
├── agents/        # Agent dataclass, kişilikler, eylemler
├── memory/        # Memory stream, retrieval, reflection
├── world/         # Dünya durumu, tick, olaylar
├── llm/           # Ollama client, token sayma, JSON parse
├── translation/   # NLLB çeviri, isim koruma
└── ui/            # Streamlit arayüz
prompts/           # Tüm prompt'lar .txt olarak
data/              # Save dosyaları + seed verisi
logs/              # LLM çağrı logları
tests/             # pytest
third_party/       # GovSim klonu
```

## Geliştirme aşamaları

Detay için `DECISIONS.md`. Özet:

- **Aşama 0:** Ortam (mevcut)
- **Aşama 1:** GovSim'i tanıma
- **Aşama 2:** Minimum 2 ajan + 1 kaynak, terminal
- **Aşama 3:** 5 ajan + tam sayısal sistem
- **Aşama 4:** Olay sistemi
- **Aşama 5:** NLLB çeviri katmanı
- **Aşama 6:** Streamlit arayüzü
- **Aşama 7:** Cilalama
