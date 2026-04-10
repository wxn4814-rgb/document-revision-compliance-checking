from __future__ import annotations

from pathlib import Path

from request_unit_final import RequestUnitPipelineFinal


def main() -> None:
    path = Path(__file__).resolve().parent / 'real_reviews_sample.txt'
    text = path.read_text(encoding='utf-8')
    pipeline = RequestUnitPipelineFinal()
    units, edges, rus = pipeline.run(text)

    targets = {ru.target_entity for ru in rus}

    expected = {
        '图3图例',
        '基线方法定义',
        '结果讨论',
        '数据集配对结论',
        '拼写/排版修正',
        '第190行变量定义',
        '概念映射',
        '表2-H值含义说明',
        '表2列顺序',
        '图4图例',
        '图3排序说明',
        '三层级认知过程模式-理论合理性',
        '三层级认知过程模式-必要充分性',
        '三层级认知过程模式-问题覆盖性',
        '三层级认知过程模式-基准一致性',
        '提出的方法-自反思替代性',
        'DualFocus比较',
        '评估数据集规模充分性',
    }

    missing = sorted(expected - targets)

    assert 18 <= len(rus) <= 24, f'RU 数量异常: {len(rus)}'
    assert not missing, f'关键 target 缺失: {missing}'
    assert '未解析对象' not in targets, '仍存在未解析对象'

    print('Validation passed.')
    print(f'Units={len(units)}, Edges={len(edges)}, RUs={len(rus)}')
    for ru in rus:
        print(f'{ru.id}\t{ru.action_demand}\t{ru.target_entity}')


if __name__ == '__main__':
    main()
