# Ego4D BS16 final retrieval evaluation

The 2,906-step main SFT checkpoint was evaluated with teacher forcing on all 574 validation questions. No model updates were performed. Each question uses the frozen Writer features from its own clip. A positive frame belongs to any annotated gold chunk. Each chunk contains eight sampled frames. The four memory heads independently select 16 frames each, so duplicate frame selections across heads count separately.

- prompt uses only the last prompt state, before the first generated token.
- targets uses all 75,419 supervised prediction positions, including delimiters. This includes the prompt measurement as its first position per question.
- think and answer use teacher-forced prediction positions within each field, excluding delimiters.
- doc_access_acc is the fraction of valid selected indices belonging to positive chunks, following the text implementation. On targets this is 669,992 / 4,826,816. For single-gold questions the maximum is 8 / 16.
- top16_gold_mass sums positive-frame probabilities after the top-16 softmax per head, then averages across heads and positions. Probabilities are measured before casting to BF16 for the value product.
- per_head_hit counts head-position pairs with at least one positive frame. any_head_hit pools all four heads. all_gold_any_head requires all gold chunks to appear somewhere in that union at the same position.
- dense_gold_mass and dense_R1 use the full valid bank, pooling frame probabilities into chunks and averaging heads. sparse_R1 uses the actual top-16 weights. access averages per-head negative log probability of the gold set with nonpositive immediate neighbors excluded from the denominator. uniform_mass is the expected positive fraction for uniform retrieval at each position.
- All summaries weight rows by positions. The multi subset requires two evidence chunks. Per-query identifiers are arbitrary validation row numbers. Rates are fractions. Retrieval coverage alone does not establish answer correctness.
- Prompt dense mass, R1 and access matched all original final validation records exactly. The largest per-question discrepancies across targets were below 7e-7 for dense mass and 4e-6 for access. Dense R1 matched exactly.
