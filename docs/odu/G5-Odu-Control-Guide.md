# Tessera | The artist’s Odù control guide

Start with a decision you want to hand over: where a shape repeats, when a line turns, or how colour moves across the ground. Odù supplies a pattern of relationships. Strength gives that pattern more or less say. **You can ask for a different rhythm without asking for more ink.**

## First print: let one mark answer another

1. Open G5.01 in the supplied workflow folder. Put the bundled inputs in ComfyUI’s input directory. No photograph or checkpoint is needed. Leave the two drawings connected to TesseraProof.
2. On TesseraOduQuick choose marks, Primary, strength 1. Switch enabled on. Compare the parallel lines with the places that close into contours. The reference remains off.
3. Try Rhythmic. Keep the pitch, colour and two cuts unchanged. Then turn enabled off. The change panel should go black. That is the control, not a failed print.
4. To use the advanced panel instead, replace Quick with TesseraOdu. Set mode to recursive and only marks to 1. Set parents, children, colour, conditioning and registration to 0. Leave the voice selectors on inherit.

![Parallel and contour on a single population](01.jpg)

## Pick one job

| Quick job or advanced weight | What you hand over | Where to look |
|---|---|---|
| parents | Where large regions gather, stretch or break | Hosts first, then divisions. A change here travels downstream. |
| children | Which drawn specimen goes where | Use two clearly different outlines. One specimen can hide the effect. This is not feature depth. |
| marks | How strokes move, space themselves and answer another family | Monochrome. Set cut to parallel and countercut to contour. Without a second cut, spacing and phrasing may still change. |
| colour | Where pigments are distributed | Compare colour fields, not palettes. Advanced colour covers shapes and ground. Quick colour isolates the shape driver. |
| ground | Where the spaces between shapes participate | Quick ground silences the shape driver. Shared parents and inherited pigment choices can carry some influence across a border. |
| conditioning | Which of two text instructions is favoured locally | Wire both masks into two regional prompts. Compare raw decodes. No sampler means no visible change in the print. |
| registration | Where a second impression is stronger or quieter | Connect return_weight to Register and enable it. Zero gives even pressure. To remove the impression, turn Register off. |
| all | Hand over all jobs together | Compare divisions, marks and colour separately. Quick previews the marks signal in this mode. |


Choose portrait framing for paired or joint and square for pockets. Framing changes only the field preview. Teal and rust indicate opposite signs. Cream means near zero, not a promise of blank paper. The parents preview shows the site-density component, not the whole growth calculation. A negative field favours the countercut here; it does not always mean less ink.


## Decide how the instructions travel

- **mode:** Off removes named and recursive instructions in this branch. Recursive carries earlier decisions into smaller ones through STFX. Direct repeats the signature with no inherited sign product. Lineage reads it along Spectre ancestry. Matched recursive, matched direct and shuffled are comparison tools.
- **principal:** Main voice. Choose one of four groups or sixteen names. Try the same group with two cuts before drawing conclusions about its visual character.
- **strength:** Try 0, 0.5 and 1. Full authority is not maximum complexity. A region can appear or disappear at a threshold. Other controls, including the source drawing, still act.
- **scale:** Macro listens to broad movements, cell to the middle layer and its reversal, fine to the smallest layer and its reversal. All combines them. This selects the information, not its destination. A macro movement can govern fine marks. Change pitch to make cells larger.
- **variation:** Lets mark authority fluctuate across the page. It does not scatter sites. If marks is zero, there is nothing to vary.
- **control_seed:** Recasts text, local variation and shuffled comparisons. A plain named solo with variation zero is intentionally unchanged.
- **text and custom:** First select text or custom as a voice. Words select four names deterministically; they are not an image prompt. For custom, supply sixteen bits in row order, for example 0101 1100 1011 0001.


## Add a second voice

Choose a **counter**, then a **relation**. Solo ignores it. Blend gives it the share set by **balance**. Alternate shifts that share locally using the broad signal; without macro it acts like blend. Opposition ignores the counter and uses the negative of the principal. At 0.5 the two cancel on inherited routes. Choosing two complementary names is not the same operation.

![Different ways of combining voices](05.jpg)

The seven selectors are macro_voice for hosts, cell_voice for species placement, mark_voice for drawing, colour_voice for drawn shapes, ground_voice for the spaces between, prompt_voice for the two masks, and return_voice for the last impression. Each offers the same choices:

- **Inherit:** Follow the principal and counter mix.
- **Opposite:** Reverse that mix only for this job.
- **Silent:** Remove this direct instruction. It does not remove the underlying shapes or marks.
- **A name, text or custom:** Replace the mix here. Master strength, the route weight and scale still apply.

## Read a small change

TesseraProof places A on the left, B in the middle and their absolute difference on the right. Gain brightens only that last view. Black means unchanged. A large difference does not mean a better composition. Keep the input and seed fixed; compare one job at a time.


If nothing moves, check enabled or mode, master strength, the job weight, silent overrides, an equal opposition, identical principal and counter, and whether you are viewing the right output. A colour-only test need not change a single binary pixel. A prompt mask is not an overprint.

## Read the individual signatures

![Four opposing examples](07.jpg)

Use the attached atlas as a visual index rather than assigning permanent styles to names. Look for passages that answer across the page, repeated turning points, and quiet areas that shift when you change only the voice.

- [Sixteen signatures, fixed mesh](O2-autonomous-locked.jpg)
- [Which scale carries the movement?](O3-autonomous-scales.jpg)
- [Direct, recursive, permuted and off](O1-autonomous-controls.jpg)

The mapping is experimental, not a statement about traditional meanings. The group's mathematical operation is documented in the accompanying O study. Use OduStudy or G1 inputs. The separate ColourScore group on the older ChromaticStudy is not the master switch for this branch.
