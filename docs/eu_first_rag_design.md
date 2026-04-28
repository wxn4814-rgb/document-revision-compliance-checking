# EU-First RAG Retrieval Design

```mermaid
flowchart LR
    RU[RequestUnit]
    EU[EvidenceUnit Corpus]

    RU --> QV[Multi-view Query Builder]
    QV --> Q1[full request]
    QV --> Q2[target and aspect]
    QV --> Q3[location and path]
    QV --> Q4[operation and change]
    QV --> Q5[quoted anchors]

    EU --> EV[EU Multi-view Vectorizer]
    EV --> E1[content view]
    EV --> E2[path view]
    EV --> E3[operation view]
    EV --> E4[diff view]
    EV --> E5[anchor and joint view]

    Q1 --> DENSE[Dense Semantic Retrieval<br/>Qwen embedding cosine]
    Q2 --> DENSE
    Q3 --> DENSE
    Q4 --> DENSE
    Q5 --> DENSE
    E1 --> DENSE
    E2 --> DENSE
    E3 --> DENSE
    E4 --> DENSE
    E5 --> DENSE

    Q1 --> LEX[BM25 Lexical Safety Net<br/>exact wording and term overlap]
    Q2 --> LEX
    Q4 --> LEX
    Q5 --> LEX
    EU --> LEX

    Q3 --> LOC[Structural Locator<br/>section path, title, paragraph, sentence]
    EU --> LOC

    Q3 --> GATE[Location Scope Gate<br/>hard filter when location is explicit]
    EU --> GATE

    DENSE --> UNION[Union Internal EU Pool<br/>high recall, deduped]
    LEX --> UNION
    LOC --> UNION
    GATE --> UNION
    UNION --> HARD[Apply Location Hard Filter<br/>target and semantic cannot cross scope]
    HARD --> FAM[Same-family Expansion<br/>block/span companions inside scope]
    FAM --> COMP[Coverage + MMR Compression<br/>slot protection, structural protection, diversity]
    COMP --> PIN[Precision Input EU Set<br/>bounded candidates]
    PIN --> LLM[Qwen EU Selector<br/>location-strict minimal evidence]
    LLM --> OUT[RelevantEvidenceSet]
```

## Layer Contract

Recall layer:

- Index object: `EvidenceUnit`
- Retrieval: multi-view dense retrieval, BM25 lexical safety net, structural locator
- Location policy: explicit location is a hard scope gate; target/semantic only rank EU inside that scope
- Recall protection: same-family block/span expansion inside the location scope
- Compression: coverage/MMR with slot protection and structural-location protection
- Output: bounded EU candidate set for precision layer

Precision layer:

- Input object: `EvidenceRetrievalHit`
- Model: Qwen LLM selector
- Objective: apply strict location filtering and select the minimal sufficient EU set
- Output: `RelevantEvidenceSet`
