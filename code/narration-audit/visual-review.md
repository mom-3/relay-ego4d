# Narration and visual evidence

I reviewed IDs 1–24 in the seeded sample. Each example came from a separate parent video with local training frames. I judged the eight cached frames in the chunk containing the narration timestamp.

Ten examples clearly supported the main action, nine had partial support, and five had no usable visual evidence for the specific claim. None clearly contradicted the narration. These grades reflect support in the sampled training frames. The full-rate footage, audio, and adjacent chunks could clarify unresolved cases. ID 14 clearly shows the crouch later in the six-second window than the timestamp suggests. ID 24 illustrates how late-chunk timestamps can fall after the last cached sample.

Specific positive evidence includes ironing a mask, writing in a notebook, sanding a timber post and closing a drawer. Occlusion, small movements, action timing, and audio-only labels produced weaker matches. Person aliases such as J and generic labels such as “makes some steps” can also yield several plausible positives within an episode.

Start with visible actions and objects, and treat immediate neighbors as uncertain near chunk boundaries. Repeated near-identical events should be grouped as possible positives or left out of the negatives. Hold out by parent before constructing tasks and deduplicate overlapping clips and narration passes.
