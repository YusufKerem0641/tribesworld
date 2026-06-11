"""TribesWorld: çok ajanlı pekiştirmeli öğrenmeyle kabile hayatta kalma simülasyonu.

İki kabile, bölgesel kaynaklar için rekabet eder; ajanlar (küçük ağlar, LLM yok)
hayatta kalmayı, kaynak yönetimini ve takım davranışını deneyimden öğrenir.
Sıfırdan PyTorch: MAPPO (CTDE), vektörize eğitim, 2D çok-ortam izleyici.

Modüller:
  envs/tribes.py   dünya (bölgeler, lojistik kaynak, inşa, karışık ödül)
  envs/vec_env.py  M paralel ortam sarmalayıcısı
  networks.py      CTDE aktör-kritik
  vec_mappo.py     vektörize MAPPO trainer
  train_tribes.py  eğitim girişi
  render_tribes.py 2D izleyici (panel ızgarası)
"""
