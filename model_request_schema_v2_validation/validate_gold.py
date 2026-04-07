from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from request_unit_final import RequestUnitPipelineFinal, load_gold_request_units


def main() -> None:
    root = Path(__file__).resolve().parent
    text = (root / 'real_reviews_sample.txt').read_text(encoding='utf-8')
    gold = load_gold_request_units(root / 'datasets' / 'gold_request_units_v1.json')

    pipeline = RequestUnitPipelineFinal()
    units, edges, rus = pipeline.run(text)

    gold_targets = {g.target_entity for g in gold}
    pred_targets = {ru.target_entity for ru in rus}
    target_recall = len(gold_targets & pred_targets) / len(gold_targets) if gold_targets else 1.0

    gold_pairs = {(g.target_entity, g.action_demand) for g in gold}
    pred_pairs = {(ru.target_entity, ru.action_demand) for ru in rus}
    pair_recall = len(gold_pairs & pred_pairs) / len(gold_pairs) if gold_pairs else 1.0

    missing_targets = sorted(gold_targets - pred_targets)
    missing_pairs = sorted(gold_pairs - pred_pairs)

    print('Gold validation passed.' if not missing_targets else 'Gold validation finished with gaps.')
    print(f'Units={len(units)}, Edges={len(edges)}, RUs={len(rus)}')
    print(f'Target recall={target_recall:.3f}')
    print(f'Target+action recall={pair_recall:.3f}')
    if missing_targets:
        print('Missing targets:', missing_targets)
    if missing_pairs:
        print('Missing target/action pairs:', missing_pairs)


if __name__ == '__main__':
    main()
