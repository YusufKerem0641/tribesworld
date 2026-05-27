# Karar Günlüğü

Her aşama sonunda burada özet karar girilir. Format: `## Aşama X — başlık` + bullet'lar. İptal edilen kararların üstü çizilir (~~strikethrough~~), silinmez.

## Aşama 0 — Ortam (devam ediyor)

### Karar verilenler

- **Python sürümü:** 3.10.12 (sistemde mevcut). 3.11 kurulmuyor; type hint syntax 3.9+ çalışıyor, async kullanmıyoruz.
- **Klasör yolu:** `/home/ceostech/Desktop/Test/simulation` (ASCII; orijinal `simülation`'dan taşındı).
- **OS:** Ubuntu 22.04.5 LTS, kernel 6.8, RTX 4050 6 GB VRAM, CUDA 13.0 sürücü 580.126.
- **LLM motoru:** Ollama (localhost:11434).
- **Ana model:** `llama3.1:8b-instruct-q4_K_M` (~4.7 GB).
- **Yedek model:** `qwen2.5:7b-instruct`.
- **Çeviri:** NLLB-200 distilled-600M (CPU, transformers).
- **Embedding:** Henüz net değil — `nomic-embed-text` (Ollama üzerinden) veya `sentence-transformers` MiniLM. Aşama 2'de seçilecek.
- **Veri:** JSON dosyaları (saves), gerekirse SQLite. Şimdilik JSON.
- **Logging:** loguru, DEBUG seviyesi, her LLM çağrısı kaydedilir (model, prompt_tokens, response_tokens, süre).

### Bekleyen ölçümler (kurulumlar bitince doldurulacak)

- [ ] Llama 3.1 8B Q4 ilk yanıt süresi (cold start)
- [ ] Llama 3.1 8B Q4 sürekli token/sn
- [ ] Llama 3.1 8B Q4 VRAM kullanımı
- [ ] Qwen 2.5 7B karşılaştırma ölçümleri
- [ ] NLLB-200 yükleme süresi + RAM kullanımı
- [ ] NLLB-200 cümle başına çeviri süresi

### Açık sorular (sonraki aşamalara devredildi)

- Embedding modeli seçimi
- Ölüm mekaniği (gerçek ölüm vs. kritik durum)
- Oturum sonu koşulu (sabit tick vs. koşullu)
- Reflection eşiği (100/150/dinamik)
- Can karakterinin sırrı (içerik + ortaya çıkma zamanı)
