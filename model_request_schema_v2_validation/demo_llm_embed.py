from __future__ import annotations

from pathlib import Path

from request_unit_final import LLMStageConfig, PromptReadyLLMStub, RequestUnitPipelineFinal


def main() -> None:
    path = Path(__file__).resolve().parent / 'real_reviews_sample.txt'
    text = path.read_text(encoding='utf-8')

    pipeline = RequestUnitPipelineFinal(
        llm_client=PromptReadyLLMStub(),
        llm_config=LLMStageConfig(
            enable_discourse_enhancement=False,
            enable_object_refinement=False,
            enable_edge_reranking=False,
            enable_request_normalization=False,
        ),
    )

    units, edges, rus = pipeline.run(text)
    print(f'LLM scaffold ready. Units={len(units)}, Edges={len(edges)}, RUs={len(rus)}')


if __name__ == '__main__':
    main()
