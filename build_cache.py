"""Membuat ulang model_cache.joblib (jalankan setelah mengubah model.py/dataset).

    python build_cache.py
"""
import time

from model import CACHE_FILE, save_models_cache

start = time.time()
save_models_cache()
print(f"Selesai dalam {time.time() - start:.1f} detik -> {CACHE_FILE.name} "
      f"({CACHE_FILE.stat().st_size / 1024:.0f} KB)")
