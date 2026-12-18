# Spot checks of the eight-frame inputs

I inspected four accepted substitutions and four accepted originals sampled from the first 341 completed pairs. These are qualitative examples, not a precision estimate. The full-rate video may show additional evidence.

| ID | Type | Observation |
|---|---|---|
| 1054 | Same clip | Scissors are in use over a pan throughout. The pickup itself is missing. This illustrates a false acceptance of a transition. |
| 1087 | Same clip | Stirring a white mixture in a bowl with a spoon is visible even in this shifted chunk. The exact ingredient is uncertain. |
| 1065 | Same clip | A green container appears at the sink, but its contents are hard to establish. |
| 1067 | Same clip | The wearer handles pale material near a box. Whether these are paper bags is unclear. |
| 172 | Original | The hand holds the ball down and then releases it onto the path. Supported. |
| 594 | Original | A left hand reaches for and grasps a green pepper. Supported. |
| 974 | Original | The wearer handles packaging, but exact material and completed opening are uncertain. |
| 419 | Original | A hand reaches toward the laptop edge. The actual unplugging is difficult to verify. |

Before using one-hot time labels, explicitly check for changes of state for verbs such as pick up, release, connect and disconnect. A plausible alternate time may be another positive. Move ambiguous examples to review instead of hard negative mining.

## Four additional cross-parent acceptances

Among four cross-parent controls inspected after about 900 requests, 1121 shows eating utensils without clear evidence of a brush being put down. In 1156 a bystander seems to hold a phone but this does not establish that the camera wearer is holding one. In 1169 paper is manipulated but its material is unclear. In 1151 the frames do not establish acrylic sheets. The model can overaccept plausible nouns or assign an action to the wrong person. These controls were selected among accepted cases, so this is not a random quality estimate for original narrations.
