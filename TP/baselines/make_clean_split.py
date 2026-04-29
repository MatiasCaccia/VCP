"""
Genera metadata_clean.json con splits sin data leakage.

El split original en metadata.json fue hecho por clip, lo que permite que
clips del mismo video fuente queden en train y test simultáneamente.

Este script agrupa los clips por video fuente y splitea a nivel de fuente:
todos los clips de un mismo video original van al mismo split.

Ejecutar desde TP/:
    python baselines/make_clean_split.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

SEED      = 42
VAL_RATIO  = 0.15
TEST_RATIO = 0.15

random.seed(SEED)


def source_video(path: str) -> str:
    """Extrae el nombre del video fuente quitando el sufijo de clip _N."""
    name = Path(path).name
    parts = name.rsplit('_', 1)
    return parts[0] if len(parts) == 2 else name


def main():
    with open('processed_data/metadata.json') as f:
        meta = json.load(f)

    # Reunir todos los clips (sin importar su split original)
    all_items = meta['train'] + meta['val'] + meta['test']

    # Agrupar clips por (clase, video fuente)
    # estructura: class_label -> source_name -> [items]
    by_class_source = defaultdict(lambda: defaultdict(list))
    for item in all_items:
        sv = source_video(item['path'])
        by_class_source[item['label']][sv].append(item)

    train_items, val_items, test_items = [], [], []

    for label in sorted(by_class_source.keys()):
        sources = list(by_class_source[label].items())   # [(source_name, [items]), ...]
        random.shuffle(sources)

        n = len(sources)
        n_test = max(1, round(n * TEST_RATIO))
        n_val  = max(1, round(n * VAL_RATIO))
        n_train = n - n_val - n_test

        train_sources = sources[:n_train]
        val_sources   = sources[n_train:n_train + n_val]
        test_sources  = sources[n_train + n_val:]

        for _, clips in train_sources:
            train_items.extend(clips)
        for _, clips in val_sources:
            val_items.extend(clips)
        for _, clips in test_sources:
            test_items.extend(clips)

    # Verificar: ningún video fuente debe aparecer en más de un split
    def sources_in(items):
        return {source_video(it['path']) for it in items}

    tr_src  = sources_in(train_items)
    val_src = sources_in(val_items)
    tst_src = sources_in(test_items)

    overlap_tv = tr_src & val_src
    overlap_tt = tr_src & tst_src
    overlap_vt = val_src & tst_src

    print(f"Train clips : {len(train_items)}")
    print(f"Val   clips : {len(val_items)}")
    print(f"Test  clips : {len(test_items)}")
    print(f"Total       : {len(train_items) + len(val_items) + len(test_items)}")
    print(f"\nSolapamiento train∩val  : {len(overlap_tv)}")
    print(f"Solapamiento train∩test : {len(overlap_tt)}")
    print(f"Solapamiento val∩test   : {len(overlap_vt)}")

    # Distribución por clase en test
    from collections import Counter
    print("\nClips por clase en test:")
    cnt = Counter(it['class'] for it in test_items)
    for cls, n in sorted(cnt.items()):
        print(f"  {cls:30s}: {n}")

    # Guardar
    clean_meta = {
        'classes':          meta['classes'],
        'num_classes':      meta['num_classes'],
        'train':            train_items,
        'val':              val_items,
        'test':             test_items,
        'stats': {
            'train': len(train_items),
            'val':   len(val_items),
            'test':  len(test_items),
        },
        'split_strategy': 'by_source_video_no_leakage',
        'seed': SEED,
    }
    out = Path('processed_data/metadata_clean.json')
    with open(out, 'w') as f:
        json.dump(clean_meta, f, indent=2)
    print(f"\nGuardado: {out}")


if __name__ == '__main__':
    main()
