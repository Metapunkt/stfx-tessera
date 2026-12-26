# Tessera | Node and socket guide

In ComfyUI, hover over a node title for its purpose. Pause over a control or socket for the local instruction. If nothing appears, search Settings for **Enable Tooltips**. This reference is generated from the help served by the tested pack. Use Find to locate a node or socket.

## Where to begin

- **First print:** Grow → population → Print. Connect Grow.divisions_only to Preview Image before judging the print.
- **Two interpretations:** Connect one population to two Print nodes. Feeding a print into Studio starts a different construction.
- **Sampling:** Send the same population, scaffold, marks, ink_plan and paper_plan to Sampling Score. Encode its guide with VAE Encode. Use that latent for Ingrain.guide and, if desired, the sampler start.
- **Matching checkpoint:** Use the same SDXL checkpoint for MODEL, both prompt encoders’ CLIP and the VAE on both sides. Send the guided model from Ingrain to KSampler.
- **No visible change:** Look for the switch or companion input first. For example, connect a cell sheet before expecting Hatch to differ from Parallel on the ground.

## Start and compare

### Grow

Start here. Grow cells with or without a picture. Preview divisions_only, then send population to Print.

Search terms: start here, make cells, mesh, autonomous pattern.

| Where | Name | What to do |
|---|---|---|
| Input | `canvas` | Auto keeps the whole subject or uses a square without one. Fixed formats crop. Paper and extend fit the subject into a portrait. |
| Input | `family` | Choose the underlying organisation. Try coursed for long paths, faceted for planes or interlocking for neighbours. Check the divisions, not the ink. |
| Input | `parent_size` | Larger values give the founding cells more space. Child detail can still develop inside them. |
| Input | `generations` | More rounds give cells more opportunities to divide. Zero keeps the initial subdivision, not just the parents. |
| Input | `quiet_detail` | Raise if tiny details create too many cells. Needs a subject. This softens the input, not the finished marks. |
| Input | `expand_range` | Bring out faint differences before growth. Needs a subject. Reduce if noise starts attracting too many cells. |
| Input | `drawn_share` | Connect cell_sheet first. Raise to admit more drawn specimens. This is not an exact percentage of the canvas. |
| Optional | `subject` | Connect a picture for its shapes and values. Leave empty for an autonomous print. Do not put individual cell drawings here. |
| Optional | `cell_sheet` | Isolated dark outlines on light paper. Defines possible individual cells, not their locations. |
| Optional | `gesture` | A sketch across the whole canvas to steer growth. For a single reusable outline choose cell_sheet instead. |
| Optional | `direction` | Connect OduQuick or Odu. Unconnected is neutral. |
| Output | `population` | Reusable geometry and history. Connect to Print or Impression. Share this socket across branches to keep the same cells. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `parents` | The founding territories. Compare with divisions_only to see what developed inside them. |
| Output | `read_me` | Connect Preview as Text. After running, check which controls are active and which need another connection. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### Print

Draw into existing cells. Connect several Prints to one Grow to compare cuts without moving a boundary.

Search terms: first print, ink, hatching, conceal subject.

| Where | Name | What to do |
|---|---|---|
| Input | `population` | Use Grow → population, not divisions_only. Branch this same socket to several Prints for a fair comparison. |
| Input | `cut` | Parallel follows a direction. Contour follows edges. Hatch can match parallel without drawn cells. Try a cell sheet on Grow. |
| Input | `spacing` | Increase the gap between strokes. Ink may become broader rather than lighter. |
| Input | `values` | Follow keeps source values. Group links related areas. Half ink aims for equal ink and paper. For all but Follow, use Grow or Development. |
| Input | `rhythm` | Try leave rests against carry a phrase. It reallocates emphasis, not opacity. Use Grow or Development for active roles. |
| Input | `pareidolia_enabled` | Let the subject withdraw through ink and colour, without moving a division. Off ignores the amount. |
| Input | `withdrawal` | Enable pareidolia first. Raise to let the subject recede without moving the mesh. Zero keeps the original demand. |
| Input | `mode` | Compare monochrome and tonal on one drawing. Original colour needs a subject for its hues. Strong cut increases contrast. |
| Input | `colour_moves_ink` | Permit pigments to redistribute strokes. Connect Colour Score and set occupation above zero. Compare marks before and after. |
| Optional | `score` | Optional Colour Score. With transfer off, change the pigments without moving the marks. |
| Optional | `mark_sheet` | Connect Load Image with 1 to 8 separate long strokes. This changes the pen, not the cells. Put outlines on Grow instead. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `marks` | The black-and-white stroke drawing. Compare before colour or feed Sampling Score → monochrome. |
| Output | `ink_plan` | Pigments assigned to ink. Connect to Sampling Score → ink_plan, not monochrome. |
| Output | `paper_plan` | Pigments assigned to the spaces between marks. Connect to Sampling Score → paper_plan. |
| Output | `scaffold` | Broad colour guide. Connect to Sampling Score → scaffold with marks, ink_plan and paper_plan from this Print. |
| Output | `palette` | Preview the colours actually available to this impression. This is not the Colour Score socket. |
| Output | `read_me` | Connect Preview as Text. After running, check which controls are active and which need another connection. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### Proof

Compare two aligned images. Read A, B and the difference from left to right. Black means no change.

Search terms: compare, difference.

| Where | Name | What to do |
|---|---|---|
| Input | `a` | First image, used as the reference on the left. Use a single image, not a batch. |
| Input | `b` | Second image for the centre. Match A's size and alignment so that the difference means something. |
| Input | `gain` | Magnify faint differences in the diagnostic only. The original images and the measured change stay untouched. |
| Output | `A_B_change` | Preview Image shows reference A, alternative B and their difference, in that order. |
| Output | `change` | Absolute difference only. Black means unchanged. Gain brightens this view, not the original plates. |
| Output | `measurement` | Percentage of changed pixels. View as text. This measures difference, not visual quality. |

## Advanced growth and drawing

### Structure

Choose how large territories divide. Send this plan to Development or straight to Population.

| Where | Name | What to do |
|---|---|---|
| Input | `family` | Pick the organisation of the field. Try coursed for long runs, faceted for planes or continuum to vary the balance. |
| Input | `cellularity` | Continuum only. From long courses to compact cells. No image crossfade. |
| Input | `variation` | Continuum only. Mix long and short passages at intermediate cellularity. |
| Input | `follow` | Respond to local evidence in the source. No source means no image guidance. |
| Input | `bend` | Continuum only. Curve the coordinate chart before growth. |
| Input | `rotation` | Continuum axis in degrees. |
| Input | `child_pitch` | Nominal child size in pixels for family joints and recursive eligibility. Independent of mark spacing. |
| Input | `specimens` | Share of hosts offered an inset specimen. Small hosts may decline. Zero shows the bare architecture. |
| Input | `lock` | Interlocking only. Growth across two-cell interfaces. Zero leaves the parent boundary intact. |
| Input | `generations` | Maximum recursive passes after feature development. Small children stop early. |
| Input | `selection` | Fraction offered further development. Subject to space and inherited voice. |
| Input | `inheritance` | Second and later passes: keep the earlier direction instead of following only the new shape. |
| Input | `develop` | Drawn means inset specimens only. Ground includes material between them. Reserved holes stay intact. |
| Input | `ground` | Scale the opportunity for ground regions to develop independently. |
| Input | `seam` | Interlocking: distinct keys or a tapered reciprocal bend. |
| Input | `descendant_pitch` | Zero inherits child pitch. Otherwise set an independent size floor for later splits. |
| Output | `framework` | Connect to Development to add inheritance, or directly to Population for the structural plan alone. |

### Development

Let cells inherit traits and respond to neighbours as they divide. Connect after Structure.

| Where | Name | What to do |
|---|---|---|
| Input | `framework` | Connect Structure here. For further feedback, send the result to Field before Population. |
| Input | `authority` | Source influence on growth, not ink. Zero ignores the source for geometry. |
| Input | `autonomy` | Keep the family’s own directions and intervals when the subject competes. |
| Input | `feedback` | Compare alternate legal cuts to reduce remaining tonal error. |
| Input | `transmission` | Choose what children inherit: an axis, a form, family traits or an opposing tendency. None breaks that link. |
| Input | `reciprocity` | Interlocking: reduce the advantage of faster neighbours. |
| Input | `reach` | Interlocking: scale of shared corridors. |
| Input | `frequency` | Interlocking: how often growth responds to corridors. |
| Input | `cohesion` | Interlocking: damp narrow extensions. |
| Input | `ground_agency` | Interlocking: shift the balance of speed between the two groups of founders. |
| Input | `recruit` | Organic and interlocking: let persistent contrast recruit additional founders. Zero keeps the initial count fixed. |
| Output | `framework` | Connect to Field for feedback or directly to Population. Set Population feature_depth to zero. |

### Field

Let earlier growth steer later divisions. Connect between Development and Population.

| Where | Name | What to do |
|---|---|---|
| Input | `framework` | Connect Development here, not Structure alone. Set at least two generations to see earlier growth feed back. |
| Input | `response` | Choose which earlier events guide later growth. Static keeps the initial instruction; combined listens to several cues. |
| Input | `return_strength` | How strongly earlier growth alters later divisions. |
| Input | `persistence` | How long the previous response remains active. |
| Input | `relationship` | Choose how neighbours share a boundary. Compare none with embrace or withdraw before increasing pressure. |
| Input | `pressure` | Depth of shared turns or extent of withdrawal and enclosure. |
| Input | `roughness` | Small contour changes independent of territorial movement. |
| Input | `character` | Strengthen facets or bend courses around competing hubs in mixed. |
| Output | `framework` | Pass the structure to Population → framework. The drawing appears downstream, not here. |

### Population

Build the advanced field once. Pass population to Impression and inspect divisions_only before adding ink.

Search terms: advanced growth, divisions, shared mesh.

| Where | Name | What to do |
|---|---|---|
| Input | `structure` | Use paired or joint with a framework. Pockets needs the legacy square with no framework. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `feature_depth` | Legacy source-guided cuts. Set this to zero when Development is connected; use recruitment there instead. |
| Input | `repair` | Close small breaks in a scanned outline. Start low; a high setting can seal deliberate openings. |
| Input | `fidelity` | Raise to keep the outline closer to the drawing. Lower to let it adapt to nearby shapes. |
| Input | `variation_limit` | Limit how far an outline may change. Lower fidelity before judging this control. |
| Input | `turn` | Maximum rotation in degrees. Set to zero to keep the original orientation. |
| Input | `guide_strength` | How much the spatial sketch steers growth. Zero ignores that sketch without removing it. |
| Input | `distribution` | Shift the placement of different specimens toward the field's pattern. Easiest to see with two distinct outlines. |
| Input | `cell_form` | Keep the drawn outline or make it rounder, more angular or rougher before placement. |
| Input | `cell_amount` | How far to reshape the outline. Choose a form other than as drawn to see a change. |
| Input | `openings` | Reserve keeps openings clear of ink. Develop lets the ground occupy them. |
| Optional | `sheet` | Separate closed cell outlines. With Structure, raise specimens above zero to admit them. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `direction` | Optional Odù instruction. An empty socket is neutral; one direction can steer several impressions. |
| Optional | `framework` | Connect Structure, Development or Field. Choose paired or joint, not pockets. With Development, set feature depth to zero. |
| Optional | `canvas` | Legacy keeps the earlier crop. Source preserves the whole image near its own aspect. Fixed canvases crop. Paper and extend fit into portrait. Pockets uses legacy only. |
| Optional | `expand_range` | Expand compressed values before both growth and occupation. Zero retains the input. |
| Optional | `quiet_detail` | Let larger masses lead by softening fine evidence before growth. Does not blur the output. |
| Output | `population` | Reusable geometry and history. Connect to Print or Impression. Share this socket across branches to keep the same cells. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `hosts` | Supporting territories. Compare with parents and the smaller divisions to see how the field fits together. |
| Output | `drawn_cells` | Shows which areas came from drawn specimens rather than the surrounding ground. |
| Output | `interpretation` | How Tessera read the drawing. Check for missing outlines or unwanted closed gaps before printing. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |
| Output | `parents` | The founding territories. Compare with divisions_only to see what developed inside them. |
| Output | `before_recursion` | The first subdivision before later generations. Compare with parents and the final divisions. |

### Impression

Print a population with separate controls for line endings, paper, pigment and the sampling guide.

Search terms: advanced print, paper plan, line endings.

| Where | Name | What to do |
|---|---|---|
| Input | `population` | Use Grow or advanced Population. For roles and passage controls, the population must have a development history. |
| Input | `mode` | Choose monochrome to judge marks first. Original colour uses the subject; tonal and strong cut reinterpret its values. |
| Input | `cut` | Parallel follows a direction. Contour follows boundaries. Hatch can match parallel on ground without drawn interiors. |
| Input | `countercut` | Choose a second cut for the opposing mark voice. Use a different cut and an active voice to see the contrast. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `complexity` | Raise for more changes of pace and direction inside the cells. It does not add generations. |
| Input | `influence` | How strongly the marks enter the guide image before encoding. Compare scaffold with phrased. |
| Input | `negotiation` | Allow occupation to move ink. Needs ColourScore with occupation above zero. |
| Input | `paper` | For the sketch cut: Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `mark_strength` | Let the uploaded stroke samples bend and vary the marks. Zero or an empty mark sheet leaves them out. |
| Input | `integrity` | For the sketch cut: Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `memory` | For the sketch cut: Let earlier passages influence later ones. Compare continuity across a joint rather than overall darkness. |
| Input | `countervoice` | For the sketch cut: Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `transition` | For the sketch cut: Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `stroke_irregularity` | Introduce small deviations in the pen path. Zero keeps smooth strokes without changing cell shapes. |
| Input | `edges` | Print a separate boundary stroke. Off removes the explicit stroke, not the contrast between adjacent cells. |
| Input | `edge_weight` | Change the printed edge width. Enable edges first and inspect edges_only. |
| Input | `edge_character` | Try even for a continuous line or broken for gaps. This affects the edge, not the interior cut. |
| Input | `edge_scope` | All partitions, drawn silhouettes only, or underlying hosts. In pockets mode host equals all. |
| Input | `edge_polarity` | Draw a dark boundary with ink or cut a light boundary with paper. Enable edges first. |
| Input | `edge_budget` | Counted pays for the edge from the ink allowance. Separate treats it as an additional impression. |
| Input | `edge_clearance` | Contrasting space beside the line, in pixels. Zero leaves cuts touching the edge. |
| Optional | `score` | Supply pigments here. To let them move ink, enable negotiation and raise Colour Score occupation. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Optional | `pareidolia` | With pareidolia on, raise this to let the subject recede. It changes drawing decisions, not layer opacity. |
| Optional | `passage` | Arrange movement before assigning ink. Compare sustain with interrupt. Connect Development before Population to use a passage. |
| Optional | `passage_strength` | How strongly the selected passage changes mark priorities. Ignored when passage is off. |
| Optional | `tone_route` | Faithful follows the source. Half requests equal ink and paper. Other routes use a developed field from Grow or Development. |
| Optional | `lineage_route` | Carry ancestry into marks, paper or colour. Use Grow or connect Development before Population. Off ignores this route. |
| Optional | `responsibility` | Give marks a job. Try rest or paper. Requires Grow or Development and a parallel, hatch or contour cut. |
| Optional | `role_strength` | How strongly a chosen responsibility redirects the marks. Choose a role other than off first. |
| Optional | `source_marks` | Let source differences steer mark decisions. Requires a developed population. Leave at zero for the baseline. |
| Optional | `print_voice` | Optional Odù mark voice on this impression only. Inherit uses Population. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `monochrome` | The stroke drawing without its pigments. Connect to Sampling Score → monochrome alongside the matching plans. |
| Output | `edges_only` | Explicit boundary strokes shown in black, even when the final edge is paper. Blank when edges are off. |
| Output | `ink_plan` | Pigments assigned to ink. Connect to Sampling Score → ink_plan, not monochrome. |
| Output | `paper_plan` | Pigments assigned to the spaces between marks. Connect to Sampling Score → paper_plan. |
| Output | `accents` | Inspect where contrasting colours landed before increasing their frequency. |
| Output | `palette` | Preview the colours actually available to this impression. This is not the Colour Score socket. |
| Output | `scaffold` | Broad colour guide for Sampling Score → scaffold. Keep the monochrome and both colour plans from this impression. |
| Output | `phrased` | Broad values with stroke movement included. Send to VAE Encode for this route, not to Sampling Score → scaffold. |
| Output | `first` | Weight for the first regional prompt. Use with a conditioning mask, not as a sampler noise mask. |
| Output | `second` | Complement of first. Use for the other regional prompt, not the sampler's negative prompt. |
| Output | `return_weight` | Optional local emphasis for Register → return_weight. Does not add ink on its own. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### ColourScore

Choose pigments from colours you type, a swatch sheet or the subject. Send score to Print or Impression.

Search terms: palette, swatches, pigment, color.

| Where | Name | What to do |
|---|---|---|
| Input | `authority` | Choose where colours come from. Use dabs for separate chips on plain paper, image for touching colours, hex for typed colours. |
| Input | `swatches` | With hex selected, enter 2 to 16 colours separated by spaces or commas. Try #142835 #BE562F #F2D9AE. |
| Input | `hue` | Starting hue in degrees for generated colours. Try 30 for orange or 210 for blue. |
| Input | `arc` | How far generated colours travel around the colour wheel. Reverse the sign to travel the other way. |
| Input | `saturation` | Colour intensity of the generated palette. Reduce it for greyer inks. |
| Input | `odu` | Select the colour voice for study paths that use it. Print and Impression take direction from the population instead. |
| Input | `inheritance` | Keep related cells closer to their family's pigments. Look for colour relationships across the larger shapes. |
| Input | `counterpoint` | Increase the contrast between answering pigments. Reduce it if the palette overwhelms the drawing. |
| Input | `accents` | How often to introduce a contrasting pigment. Inspect accents separately to see where it landed. |
| Input | `occupation` | How much pigment choices may redistribute ink. Enable colour_moves_ink on Print or negotiation on Impression too. |
| Input | `edge_colour` | Choose the colour of explicit boundaries. Custom uses edge_hex; two inks adds inner_hex. Enable edges downstream. |
| Input | `edge_hex` | Outer or custom boundary colour as RGB hex, for example #203548. Select custom or two inks. |
| Input | `inner_hex` | Second boundary colour for two inks. Choose a value distinct from edge_hex. |
| Optional | `palette_image` | Connect Load Image. Use dabs for at least two separated swatches with a clear margin, image for a continuous strip. |
| Optional | `territory_break` | Bring local colour changes into broad masses. |
| Optional | `accent_restraint` | Space accents apart and confine them to shorter contour passages. |
| Optional | `source_departure` | Expand the Source palette while preserving pigment lightness. Neutral references remain neutral. |
| Optional | `paper_tolerance` | For dabs, raise to ignore tinted paper or shadows. Lower it if pale swatches disappear. |
| Optional | `swatch_limit` | Maximum number of distinct dabs to keep. Larger patches are considered first. |
| Output | `score` | Pigment instructions for Print, Impression or a colour study. For a VAE guide use Sampling Score instead. |

## Odù and regional direction

### OduQuick

Give one Odù voice a single job. Try marks first, then compare the print with enabled off and on.

Search terms: Odù, single voice.

| Where | Name | What to do |
|---|---|---|
| Input | `enabled` | Switch off without losing your settings. |
| Input | `principal` | Choose the main voice. The name supplies a pattern of relationships, not a style preset. |
| Input | `job` | Choose one job to hear it alone. All previews the mark field. |
| Input | `strength` | How much say the field has before decisions. Zero means off. Not opacity, darkness or detail. |
| Input | `frame` | Shape of the instruction preview only. It does not change Grow's canvas or align a preview with a landscape. |
| Output | `direction` | Connect to Grow, Population or Odù Study. This is the instruction, not the coloured preview. |
| Output | `field` | Signed instruction only: teal and rust lean opposite ways, cream is neutral. Compare the actual drawing separately. |
| Output | `listen_for` | Connect Preview as Text to see what to compare for this job and whether the voice is off. |

### Odu

Direct growth, marks, pigments and prompt regions independently with one or two Odù voices.

Search terms: Odù, orchestration.

| Where | Name | What to do |
|---|---|---|
| Input | `mode` | Off removes the instructions. Recursive passes signs down the family tree. Direct repeats them. Lineage follows Spectre ancestry. Matched and shuffled are controls. |
| Input | `principal` | Choose the main voice. The name supplies a pattern of relationships, not a style preset. |
| Input | `counter` | Second voice for blend or alternate. Solo and opposition ignore this choice. |
| Input | `relation` | Solo uses one voice. Blend shares authority everywhere. Alternate shifts the balance locally. Opposition uses the negative of the principal field. |
| Input | `balance` | Share given to the second voice. Solo ignores it. At 0.5 opposition cancels inherited instructions. |
| Input | `strength` | How much say the field has before decisions. Zero means off. Not opacity, darkness or detail. |
| Input | `scale` | Which signals speak: broad, middle, fine or all. This does not set cell size. Alternate uses the broad signal, so without macro it becomes a blend. |
| Input | `variation` | Vary mark authority locally. No effect with marks muted. Does not scatter the mesh. |
| Input | `control_seed` | Changes variation, text casting, matched or shuffled controls. It does not recast a plain named solo. |
| Input | `text` | For a text voice only. The text selects four signatures deterministically. It is not a diffusion prompt. |
| Input | `custom` | For a custom voice only. Enter 16 binary digits in four rows, e.g. 0101 1100 1011 0001. |
| Input | `parents` | Where large regions gather, extend or break. Inspect hosts before judging the marks. |
| Input | `children` | Which of your drawn shapes lands where. Use at least two distinct shapes. Not a recursion count. |
| Input | `marks` | How lines move and space themselves. Set a different countercut to hear the response. |
| Input | `colour` | Where pigment relationships travel across shapes and ground. Choose actual colours on ColourScore. |
| Input | `conditioning` | How strongly the field shifts the two prompt masks. Needs two connected conditioning paths to affect sampling. |
| Input | `registration` | Vary the strength of a final impression by location. Connect return_weight and enable Register. Zero means even gain, not bypass. |
| Input | `macro_voice` | Choose who directs hosts. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `cell_voice` | Choose who directs drawn species. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `mark_voice` | Choose who directs line movement. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `colour_voice` | Choose who directs drawn colour. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `ground_voice` | Choose who directs ground colour. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `prompt_voice` | Choose who directs regional prompts. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Input | `return_voice` | Choose who directs final impression. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route. |
| Output | `direction` | Connect to Grow, Population or Odù Study. This is the instruction, not the coloured preview. |
| Output | `settings` | Odù settings as text. Use direction, not this record, to steer another node. |

### OduStudy

See how an Odù instruction changes a drawn population, its marks and two regional prompt masks.

| Where | Name | What to do |
|---|---|---|
| Input | `direction` | Connect Odù Quick or Odù to decide which parts of the drawing respond to the field. |
| Input | `score` | Supplies pigments only. Set the voice on the direction input, not on Colour Score. |
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Input | `cut` | Parallel follows a direction. Contour follows boundaries. Hatch can match parallel on ground without drawn interiors. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `complexity` | Raise for more changes of pace and direction inside the cells. It does not add generations. |
| Input | `influence` | How strongly the marks enter phrased before encoding. Compare it with the broad scaffold. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Optional | `countercut` | Choose a second cut for the opposing mark voice. Use a different cut and an active voice to see the contrast. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `monochrome` | The black-and-white drawing. Compare it with the unshaded divisions to judge what the ink adds. |
| Output | `scaffold` | Broad guide before the fine marks. Use this for the overall colour and value structure. |
| Output | `phrased` | Broad values with stroke movement included. Send to VAE Encode for this route, not to Sampling Score → scaffold. |
| Output | `first` | Weight for the first regional prompt. Use with a conditioning mask, not as a sampler noise mask. |
| Output | `second` | Complement of first. Use for the other regional prompt, not the sampler's negative prompt. |
| Output | `return_weight` | Optional local emphasis for Register → return_weight. Does not add ink on its own. |
| Output | `hosts` | Supporting territories before the finer divisions. Compare with divisions_only to see the added detail. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

## Sampling and the second impression

### SamplingScore

Turn the scaffold, marks and two pigment plans into a guide for VAE Encode. Use one population throughout.

Search terms: guide image, before VAE.

| Where | Name | What to do |
|---|---|---|
| Input | `population` | Use the same Grow or Population that fed the print. Do not substitute a second mesh of the same size. |
| Input | `scaffold` | Connect Print or Impression → scaffold. Use the broad colour plan, not print, phrased or divisions_only. |
| Input | `monochrome` | Connect Print → marks or Impression → monochrome. Use the black-and-white drawing, not the colour print. |
| Input | `ink_plan` | Connect ink_plan from the same Print or Impression. It supplies colour for the dark side of the cut. |
| Input | `paper_plan` | Connect paper_plan from that same print. This colours the spaces between marks. |
| Input | `pigment` | Raise to favour the ink and paper colours over the broad scaffold. Zero uses the scaffold colours. |
| Input | `stroke` | Raise to carry more of the dark and light intervals into the encoded guide. |
| Output | `guide` | Image for VAE Encode. The resulting latent goes to Ingrain → guide. Use the same checkpoint VAE for decoding. |

### Ingrain

Guide SDXL during sampling with an encoded Tessera score. Connect the output model to KSampler.

Search terms: guide diffusion, SDXL.

| Where | Name | What to do |
|---|---|---|
| Input | `model` | Use MODEL from the SDXL checkpoint. Use its CLIP for both prompts and its VAE to encode and decode. Do not mix in a separate CLIP. |
| Input | `population` | Use the exact population connected to Sampling Score. Keep the canvas and latent dimensions aligned. |
| Input | `guide` | Sampling Score → VAE Encode → guide. Use one four-channel SDXL latent at native size, not the unencoded image. |
| Input | `enabled` | Off passes the original model through. Enable it and raise at least one of parents, cells or marks. |
| Input | `strength` | Return toward the score during denoising. Zero bypasses. |
| Input | `parents` | Hold broad relationships between territories. Raise this if the main masses drift during sampling. |
| Input | `cells` | Keep local differences within each parent. Compare with parents alone to see what subdivision contributes. |
| Input | `marks` | Keep fine drawing intervals. Reduce if the result becomes too rigid or striped. |
| Input | `window` | Early acts while broad forms emerge. Late acts closer to the final detail. Staged varies guidance over the run. |
| Output | `model` | Connect this guided MODEL to KSampler. Keep the same checkpoint's CLIP for both prompt encoders. |
| Output | `coverage` | Use Preview as Text to check whether guidance ran and how many parent and cell labels reached latent resolution. |

### Register

Optionally bring lines, colour or marks back after decoding. This is a second impression, not sampling guidance.

Search terms: second impression, overlay.

| Where | Name | What to do |
|---|---|---|
| Input | `image` | Connect the decoded image before any second impression. Use one image at the same framing as the divisions. |
| Input | `divisions` | Connect the originating divisions_only plate, not the shaded print. The dimensions must match the decoded image. |
| Input | `enabled` | Off returns the image unchanged. Turn on only to compare an optional second impression after decoding. |
| Input | `amount` | How strongly to print the divisions. Zero removes these lines but not a separate colour or mark return. |
| Input | `weight` | Line width for returned divisions. Three keeps their original mask; lower thins, higher thickens. |
| Input | `ink` | Turn adapts the line to the local lightness. Black and white are fixed. Pigment uses your hex colour. |
| Input | `pigment` | Line colour in RGB hex, for example #F5BF70. Select pigment under ink to use it. |
| Input | `selectivity` | Raise to favour edges in busy areas and spare quiet surfaces. Zero applies lines evenly. |
| Input | `colour` | Bring back the original scaffold colours. Connect scaffold first or leave at zero. |
| Input | `impression` | Bring local marks back into the decoded image. Connect marks first or leave at zero. |
| Optional | `scaffold` | Original broad colour guide, aligned with the decode. Required when colour is above zero. |
| Optional | `marks` | Original black-and-white stroke plate, not the divisions. Required when impression is above zero. |
| Optional | `return_weight` | Optional local control from Impression or Odù Study. Use the same size and framing as the decode. |
| Output | `impression` | Image after the optional return of lines, strokes or colour. Compare with the raw VAE decode. |

### Return

Borrow broad shapes, small details or colour from a decoded result for the next study.

| Where | Name | What to do |
|---|---|---|
| Input | `source` | Original image for the next study. All three borrowing controls at zero keep this image. |
| Input | `proposal` | Decoded alternative. Match the framing first; it is fitted to the source size. |
| Input | `mass` | Borrow large areas of light and dark from the proposal without taking all its detail. |
| Input | `detail` | Borrow fine differences such as grain and strokes. Radius determines what counts as fine. |
| Input | `colour` | Borrow the proposal's hues separately from its pattern of light and shade. |
| Input | `radius` | Blur radius in pixels separating broad values from detail. Larger values put wider features in the detail band. |
| Output | `study_source` | Revised image for the next study. Feed a new downstream branch, not a loop back to the same node. |

### Stencils

Separate a monochrome drawing into masks for seams, interior ink and interior paper.

Search terms: ink mask.

| Where | Name | What to do |
|---|---|---|
| Input | `divisions_only` | Connect the unshaded divisions that belong to this monochrome drawing. |
| Input | `monochrome` | Black marks on white paper from the same field as divisions_only. Do not use the coloured print. |
| Input | `width` | Expand the seam mask by this many pixels on either side. Zero keeps the original width. |
| Output | `seam` | Mask of the boundaries, widened by the selected pixel radius. |
| Output | `ink_interior` | Ink mask with the seam area excluded. Use to affect the drawn interior alone. |
| Output | `paper_interior` | Paper mask away from the seams. Use to change the spaces between the marks. |

### Weave

Build broad colour areas and two complementary prompt masks. Turn on relief only for a lit grey study.

| Where | Name | What to do |
|---|---|---|
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Input | `strength` | Raise to favour the constructed field over smoothed source values. In relief mode this controls shading. |
| Input | `azimuth` | Direction of the light in degrees. On Weave this only acts when relief is on. |
| Input | `relief` | Off keeps a flat guide. On replaces colour with lit greyscale and activates azimuth. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `score` | Optional Colour Score supplies the palette for a flat scaffold. Relief uses lit grey instead. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `scaffold` | Broad image for VAE Encode. To add stroke movement first, use registration with Phrasing. |
| Output | `role_field` | Preview of how areas divide their roles. With relief on, this shows the underlying height field. |
| Output | `first` | Weight for the first regional prompt. Use with a conditioning mask, not as a sampler noise mask. |
| Output | `second` | Complement of first. Use for the other regional prompt, not the sampler's negative prompt. |
| Output | `registration` | Connect to Phrasing to draw from this exact Weave construction. Do not connect to a VAE. |

### Phrasing

Add the movement of drawn marks to a Weave scaffold before encoding it.

| Where | Name | What to do |
|---|---|---|
| Input | `registration` | Connect Weave → registration to reuse its exact field and drawing inputs. This is not an image. |
| Input | `cut` | Parallel follows a direction. Contour follows boundaries. Hatch can match parallel on ground without drawn interiors. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `complexity` | Raise for more changes of pace and direction inside the cells. It does not add generations. |
| Input | `influence` | Raise to bring strokes into the phrased scaffold. At zero you can still inspect the separate marks. |
| Input | `memory` | Let earlier passages influence later ones. Compare continuity across a joint rather than overall darkness. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Output | `phrased_scaffold` | Scaffold with the drawing carried into it. Connect to VAE Encode instead of encoding the line diagram. |
| Output | `marks` | The stroke plate from this Weave field. Preview it or return it after decoding through Register → marks. |
| Output | `first` | Weight for the first regional prompt. Use with a conditioning mask, not as a sampler noise mask. |
| Output | `second` | Complement of first. Use for the other regional prompt, not the sampler's negative prompt. |

### Relief

Make an optional lit, greyscale guide from raised and recessed cells. Use Weave for a flat colour guide.

| Where | Name | What to do |
|---|---|---|
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Input | `strength` | How far lighting replaces broad values in the guide. Zero retains the broad values. |
| Input | `azimuth` | Direction of the light in degrees. On Weave this only acts when relief is on. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `scaffold` | Lit grey image for VAE Encode. The divisions output is only a diagnostic. |
| Output | `height` | Relative height before lighting. Use scaffold for the lit interpretation. |
| Output | `crest` | Weight for a prompt over raised areas. Pair with recess for the opposite areas. |
| Output | `recess` | Weight for a prompt in hollows. This complements crest. |

## Sketches and print studies

### Studio

Make a new monochrome construction from an image or guides. Use Print instead to keep an existing population.

| Where | Name | What to do |
|---|---|---|
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `structure` | Try faceted for drawn parents or organic for form-led growth. This sets the field, not the type of pen. |
| Input | `parent_pitch` | Increase the spacing between founding regions for larger territories. Use mark_spacing for the ink. |
| Input | `cellularity` | Move from longer courses toward more compact cells. Compare at a fixed parent pitch. |
| Input | `left` | First Odù group. Set mix to zero to hear it alone. |
| Input | `right` | Second Odù group. Raise mix to give this group more influence. |
| Input | `mix` | Balance the two groups. Zero favours left; one favours right. |
| Input | `mark_spacing` | Increase the interval between marks without increasing the size of the parent cells. |
| Input | `parent_emphasis` | Give founding boundaries more weight than interior marks. Reduce if outlines dominate. |
| Input | `crossing` | Choose what a mark does at a shared boundary. Local stays inside. Contact modes need two species. |
| Input | `proof_scale` | Enlarge the preview plates without adding cells. Use one to see the native output size. |
| Optional | `image` | Optional source for a new construction. Feeding a previous print here grows another field. Reuse Print to keep the same mesh. |
| Optional | `guide` | Connect Sketch Guide or Guide Compose for placement across the canvas, not an individual cell drawing. |
| Optional | `cell` | Connect Cell Sketch Guide for a local shape. For a gesture across the whole composition use guide instead. |
| Optional | `course_yield` | Allow courses to yield to the form. Compare the parents before judging the interior marks. |
| Optional | `equal_ink` | Request half ink per parent without changing geometry. Compare prints at a common ink budget. |
| Optional | `ending` | Choose what a stroke does near a boundary. Compare a flush stop with a taper or a turn back. |
| Optional | `end_reach` | How far the chosen ending reaches back along a stroke. Choose a non-native ending to see it. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `parents` | The founding territories. Compare with divisions_only to see what developed inside them. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |
| Output | `second_species` | Where the second drawing appears. With only one species this can be empty. |

### SketchGuide

Use a sketch to steer movement, spacing or boundaries across Studio. For one cell shape, use Cell Sketch Guide.

Search terms: spatial gesture.

| Where | Name | What to do |
|---|---|---|
| Input | `image` | Draw a dark gesture on white paper across the whole canvas. A blank sheet makes no instruction. |
| Input | `role` | Choose what the drawing controls: direction, a boundary, spacing or a territory. |
| Input | `strength` | How much influence to give this sketch. Zero removes its instruction without disconnecting it. |
| Input | `zoom` | Scale the guide relative to its original size. One keeps the starting scale. |
| Input | `x` | Move the spatial guide horizontally. Zero keeps the original placement. |
| Input | `y` | Move the spatial guide vertically. Zero keeps the original placement. |
| Output | `TESSERA_GUIDE` | Connect to Studio → guide, or combine with another layer through Guide Compose. |

### GuideCompose

Combine two spatial guides and decide what happens where their strokes meet.

| Where | Name | What to do |
|---|---|---|
| Input | `first` | First Sketch Guide layer. Use conflict to choose which layer leads where they overlap. |
| Input | `second` | Second Sketch Guide layer. Try a boundary over a direction sketch. |
| Input | `conflict` | Choose which sketch takes priority where they overlap, or junction to let the two meet. |
| Output | `TESSERA_GUIDE` | Connect to Studio → guide, or combine with another layer through Guide Compose. |

### CellSketchGuide

Turn one or two closed outlines into reusable cell shapes for Studio. This does not place them on the canvas.

Search terms: cell outline.

| Where | Name | What to do |
|---|---|---|
| Input | `sketch` | One closed dark outline on light paper. Leave a clear margin around the shape. |
| Input | `strength` | How far to follow the drawn outline. Zero removes the cell instruction. |
| Input | `mix` | Share given to the second drawing. Blend makes one hybrid outline; other modes place two kinds of cell. |
| Optional | `second` | Supply a second separate outline. Required for scatter, territories and dispersed. |
| Optional | `distribution` | Blend combines two outlines into one. Other choices keep two species and need the second drawing. |
| Optional | `hybrid` | Let two species borrow from each other's outlines. Use a distribution other than blend. |
| Optional | `offspring` | Choose how smaller cells relate to their parent. For selective cuts, use activity to limit where they appear. |
| Optional | `affinity` | Change how strongly related shapes gather. Compare the second-species view with the divided field. |
| Optional | `activity` | How often eligible cells develop selective cuts. Choose a selective offspring rule first. |
| Output | `TESSERA_CELL` | Connect to Studio → cell. For Silhouette Study use a single outline in blend mode. |

### SilhouetteStudy

Check whether one drawn outline keeps its shape as neighbouring cells compete for room.

| Where | Name | What to do |
|---|---|---|
| Input | `cell` | Connect a single Cell Sketch Guide set to blend. Compare the occupancy mask with the outline you supplied. |
| Input | `placement` | Compare fixed placement with relaxed spacing or competition for free space. Check occupancy for lost shapes. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Optional | `image` | Optional subject for the location of cells. Supply the outline separately through Cell Sketch Guide. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `occupancy` | White is a placed primary cell. Black is the ground left between cells. |
| Output | `placement_json` | Placement measurements. Inspect with Preview as Text alongside occupancy. |

### ShapeStudy

Test a drawn outline at different levels of the field and decide what fills the gaps.

| Where | Name | What to do |
|---|---|---|
| Input | `sketch` | One closed dark outline on light paper. Leave a clear margin around the shape. |
| Input | `level` | Choose where the outline acts. Start with primary for whole cells. Child and joint retain the supporting layout. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `fidelity` | At primary level, raise to hold the drawn silhouette as neighbours compete for space. |
| Input | `ground` | How the spaces between primary shapes develop. At other levels keep the default ground setting. |
| Input | `share` | Requested share of the second shape. Connect a second outline before changing this. |
| Input | `affinity` | Change how strongly related shapes gather. Compare the second-species view with the divided field. |
| Input | `portrait_format` | Switch from a square study to a taller frame before placing the shapes. |
| Optional | `second` | Optional second closed outline. Change share and inspect second_species to see how it is distributed. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `primary_occupancy` | White shows the primary shapes. Compare this with the complete divisions to inspect the ground. |
| Output | `scaffold` | The supporting divisions. Compare with the finished field to locate the effect of your drawing. |
| Output | `second_species` | Where the second drawing appears. With only one species this can be empty. |
| Output | `study_json` | Shape choices and measurements. Use Preview as Text for the details. |

### SketchStudy

Read cell outlines, spatial gestures and stroke samples separately. Preview interpretation to check the drawing.

| Where | Name | What to do |
|---|---|---|
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `repair` | Close small breaks in a scanned outline. Start low; a high setting can seal deliberate openings. |
| Input | `fidelity` | Raise to keep the outline closer to the drawing. Lower to let it adapt to nearby shapes. |
| Input | `variation_limit` | Limit how far an outline may change. Lower fidelity before judging this control. |
| Input | `turn` | Maximum rotation in degrees. Set to zero to keep the original orientation. |
| Input | `guide_strength` | How much the spatial sketch steers growth. Zero ignores that sketch without removing it. |
| Input | `distribution` | Shift the placement of different specimens toward the field's pattern. Easiest to see with two distinct outlines. |
| Input | `mark_strength` | Let the uploaded stroke samples bend and vary the marks. Zero or an empty mark sheet leaves them out. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `memory` | Let earlier passages influence later ones. Compare continuity across a joint rather than overall darkness. |
| Input | `countervoice` | Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `pareidolia` | With pareidolia on, raise this to let the subject recede. It changes drawing decisions, not layer opacity. |
| Input | `paper` | Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `openings` | Reserve keeps openings clear of ink. Develop lets the ground occupy them. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Optional | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `interpretation` | How Tessera read the drawing. Check for missing outlines or unwanted closed gaps before printing. |
| Output | `drawn_cells` | Shows which areas came from drawn specimens rather than the surrounding ground. |
| Output | `host` | Supporting territories around the individual drawn shapes. Compare with drawn_cells. |
| Output | `paper_candidates` | Where white passages can develop. Compare with the final print to see which openings survive. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### SurfaceStudy

Study the shape, cut and edge of drawn cells in monochrome. Inspect the edge plate separately.

| Where | Name | What to do |
|---|---|---|
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `cut` | Parallel follows a direction. Contour follows boundaries. Hatch can match parallel on ground without drawn interiors. |
| Input | `cell_form` | Keep the drawn outline or make it rounder, more angular or rougher before placement. |
| Input | `cell_amount` | How far to reshape the outline. Choose a form other than as drawn to see a change. |
| Input | `stroke_irregularity` | Introduce small deviations in the pen path. Zero keeps smooth strokes without changing cell shapes. |
| Input | `complexity` | Raise for more changes of pace and direction inside the cells. It does not add generations. |
| Input | `edges` | Print a separate boundary stroke. Off removes the explicit stroke, not the contrast between adjacent cells. |
| Input | `edge_weight` | Change the printed edge width. Enable edges first and inspect edges_only. |
| Input | `edge_clearance` | Contrasting space beside the line, in pixels. Zero leaves cuts touching the edge. |
| Input | `edge_character` | Try even for a continuous line or broken for gaps. This affects the edge, not the interior cut. |
| Input | `edge_scope` | All partitions, drawn silhouettes only, or underlying hosts. In pockets mode host equals all. |
| Input | `edge_polarity` | Draw a dark boundary with ink or cut a light boundary with paper. Enable edges first. |
| Input | `edge_budget` | Counted pays for the edge from the ink allowance. Separate treats it as an additional impression. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `repair` | Close small breaks in a scanned outline. Start low; a high setting can seal deliberate openings. |
| Input | `fidelity` | Raise to keep the outline closer to the drawing. Lower to let it adapt to nearby shapes. |
| Input | `variation_limit` | Limit how far an outline may change. Lower fidelity before judging this control. |
| Input | `turn` | Maximum rotation in degrees. Set to zero to keep the original orientation. |
| Input | `guide_strength` | How much the spatial sketch steers growth. Zero ignores that sketch without removing it. |
| Input | `distribution` | Shift the placement of different specimens toward the field's pattern. Easiest to see with two distinct outlines. |
| Input | `mark_strength` | Let the uploaded stroke samples bend and vary the marks. Zero or an empty mark sheet leaves them out. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | For the sketch cut: Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `memory` | For the sketch cut: Let earlier passages influence later ones. Compare continuity across a joint rather than overall darkness. |
| Input | `countervoice` | For the sketch cut: Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `pareidolia` | With pareidolia on, raise this to let the subject recede. It changes drawing decisions, not layer opacity. |
| Input | `paper` | For the sketch cut: Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | For the sketch cut: Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `openings` | Reserve keeps openings clear of ink. Develop lets the ground occupy them. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Optional | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `edges_only` | Explicit boundary strokes shown in black, even when the final edge is paper. Blank when edges are off. |
| Output | `interior` | The cut inside the regions. Compare with edges_only to separate the two treatments. |
| Output | `interpretation` | How Tessera read the drawing. Check for missing outlines or unwanted closed gaps before printing. |
| Output | `drawn_cells` | Shows which areas came from drawn specimens rather than the surrounding ground. |
| Output | `host` | Supporting territories around the individual drawn shapes. Compare with drawn_cells. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### ChromaticStudy

Print drawn cells in colour and compare the ink, paper and accent plans with the monochrome drawing.

| Where | Name | What to do |
|---|---|---|
| Input | `score` | Supply Colour Score. Its palette and occupation act before the final impression. |
| Input | `mode` | Choose monochrome to judge marks first. Original colour uses the subject; tonal and strong cut reinterpret its values. |
| Input | `sheet` | Use separate closed dark outlines on light paper. Draw individual cells here, not a path across the picture. |
| Input | `cut` | Parallel follows a direction. Contour follows boundaries. Hatch can match parallel on ground without drawn interiors. |
| Input | `cell_form` | Keep the drawn outline or make it rounder, more angular or rougher before placement. |
| Input | `cell_amount` | How far to reshape the outline. Choose a form other than as drawn to see a change. |
| Input | `stroke_irregularity` | Introduce small deviations in the pen path. Zero keeps smooth strokes without changing cell shapes. |
| Input | `complexity` | Raise for more changes of pace and direction inside the cells. It does not add generations. |
| Input | `edges` | Print a separate boundary stroke. Off removes the explicit stroke, not the contrast between adjacent cells. |
| Input | `edge_weight` | Change the printed edge width. Enable edges first and inspect edges_only. |
| Input | `edge_clearance` | Contrasting space beside the line, in pixels. Zero leaves cuts touching the edge. |
| Input | `edge_character` | Try even for a continuous line or broken for gaps. This affects the edge, not the interior cut. |
| Input | `edge_scope` | All partitions, drawn silhouettes only, or underlying hosts. In pockets mode host equals all. |
| Input | `edge_polarity` | Draw a dark boundary with ink or cut a light boundary with paper. Enable edges first. |
| Input | `edge_budget` | Counted pays for the edge from the ink allowance. Separate treats it as an additional impression. |
| Input | `structure` | Choose how outlines occupy the field. Pockets places whole specimens; paired and joint work with a larger supporting structure. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `repair` | Close small breaks in a scanned outline. Start low; a high setting can seal deliberate openings. |
| Input | `fidelity` | Raise to keep the outline closer to the drawing. Lower to let it adapt to nearby shapes. |
| Input | `variation_limit` | Limit how far an outline may change. Lower fidelity before judging this control. |
| Input | `turn` | Maximum rotation in degrees. Set to zero to keep the original orientation. |
| Input | `guide_strength` | How much the spatial sketch steers growth. Zero ignores that sketch without removing it. |
| Input | `distribution` | Shift the placement of different specimens toward the field's pattern. Easiest to see with two distinct outlines. |
| Input | `mark_strength` | Let the uploaded stroke samples bend and vary the marks. Zero or an empty mark sheet leaves them out. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | For the sketch cut: Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `memory` | For the sketch cut: Let earlier passages influence later ones. Compare continuity across a joint rather than overall darkness. |
| Input | `countervoice` | For the sketch cut: Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `pareidolia` | With pareidolia on, raise this to let the subject recede. It changes drawing decisions, not layer opacity. |
| Input | `paper` | For the sketch cut: Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | For the sketch cut: Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `openings` | Reserve keeps openings clear of ink. Develop lets the ground occupy them. |
| Optional | `spatial_sheet` | A gesture across the whole canvas. It steers placement and direction, not the outline of each cell. |
| Optional | `mark_sheet` | Use one to eight separate, elongated strokes on light paper. Closed cell outlines belong on the cell sheet. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Optional | `feature_depth` | Increase to subdivide around changes in the source. Inspect divisions_only to see whether the extra detail helps. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `monochrome` | The black-and-white drawing. Compare it with the unshaded divisions to judge what the ink adds. |
| Output | `edges_only` | Explicit boundary strokes shown in black, even when the final edge is paper. Blank when edges are off. |
| Output | `ink_plan` | Pigments assigned to ink. Connect to Sampling Score → ink_plan, not monochrome. |
| Output | `paper_plan` | Pigments assigned to the spaces between marks. Connect to Sampling Score → paper_plan. |
| Output | `accents` | Inspect where contrasting colours landed before increasing their frequency. |
| Output | `palette` | Preview the colours actually available to this impression. This is not the Colour Score socket. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### PrintStudy

Use two outlines to study how marks branch, end and leave room for paper.

| Where | Name | What to do |
|---|---|---|
| Input | `first` | First cell drawing. Use one closed dark outline on a light background. |
| Input | `second` | Second cell drawing. Try a visibly different silhouette so you can recognise where it appears. |
| Input | `structure` | Pockets uses whole drawings. Reserve, paired and joint work with the underlying courses. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `branch` | Choose whether paths divide or meet. Start with off to see the uninterrupted drawing. |
| Input | `paper` | Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `ending` | Choose what a stroke does near a boundary. Compare a flush stop with a taper or a turn back. |
| Input | `pareidolia` | Choose source tone and turn on pareidolia. Raise this to let the subject retreat while the divisions stay put. |
| Input | `tone` | Source follows the image. Half requests an even ink budget. Use light or dark to compare overall coverage. |
| Optional | `image` | Optional source of light and dark. Select source under tone to let it influence the ink budget. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `scaffold` | Supporting structure for this print. Compare with the divisions and paths, not a finished colour image. |
| Output | `paths` | Inspect the routes along which marks develop before judging the complete impression. |
| Output | `paper_candidates` | Where white passages can develop. Compare with the final print to see which openings survive. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### RhythmStudy

Compare long phrases, interruptions and rests while controlling how ink moves between cells.

| Where | Name | What to do |
|---|---|---|
| Input | `first` | First cell drawing. Use one closed dark outline on a light background. |
| Input | `second` | Second cell drawing. Try a visibly different silhouette so you can recognise where it appears. |
| Input | `structure` | Pockets uses whole drawings. Reserve, paired and joint work with the underlying courses. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `branch` | Choose whether paths divide or meet. Start with off to see the uninterrupted drawing. |
| Input | `paper` | Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `ending` | Choose what a stroke does near a boundary. Compare a flush stop with a taper or a turn back. |
| Input | `pareidolia` | Choose source tone and turn on pareidolia. Raise this to let the subject retreat while the divisions stay put. |
| Input | `tone` | Source follows the image. Half requests an even ink budget. Use light or dark to compare overall coverage. |
| Input | `phrasing` | Link short movements into longer runs. Inspect a passage across several cells. |
| Input | `hierarchy` | Increase the contrast between leading passages and supporting marks. |
| Input | `memory` | Negative: one recurring route. Zero: local. Positive: many routes, then long courses. |
| Input | `countervoice` | Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `scale` | Change how strongly large and small territories differ in their internal drawing. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `rotation` | Turn the broad movement in degrees without rotating the divisions. |
| Optional | `image` | Optional source of light and dark. Select source under tone to let it influence the ink budget. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `scaffold` | Supporting structure for the drawing. Compare this view while varying the rhythm. |
| Output | `paths` | Inspect the routes along which marks develop before judging the complete impression. |
| Output | `paper_candidates` | Where white passages can develop. Compare with the final print to see which openings survive. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### ConsolidatedStudy

Study how dark and light passages answer one another, including where ink moves to make space for a rest.

| Where | Name | What to do |
|---|---|---|
| Input | `first` | First cell drawing. Use one closed dark outline on a light background. |
| Input | `second` | Second cell drawing. Try a visibly different silhouette so you can recognise where it appears. |
| Input | `structure` | Pockets uses whole drawings. Reserve, paired and joint work with the underlying courses. |
| Input | `pitch` | Increase for more room between founding shapes. This is not the gap between ink strokes. |
| Input | `spacing` | Distance between strokes in pixels. Wider gaps can give you broader strokes, not necessarily less ink. |
| Input | `integrity` | Give neighbouring pieces of a stroke a better chance to read as one line rather than fragments. |
| Input | `branch` | Choose whether paths divide or meet. Start with off to see the uninterrupted drawing. |
| Input | `paper` | Choose how white space participates. Residual leaves gaps; channel gives the paper a route through the drawing. |
| Input | `transition` | Adjust how ink and paper meet. Inspect the ends of strokes where a passage crosses a cell. |
| Input | `ending` | Choose what a stroke does near a boundary. Compare a flush stop with a taper or a turn back. |
| Input | `pareidolia` | Choose source tone and turn on pareidolia. Raise this to let the subject retreat while the divisions stay put. |
| Input | `tone` | Source follows the image. Half requests an even ink budget. Use light or dark to compare overall coverage. |
| Input | `phrasing` | Link short movements into longer runs. Inspect a passage across several cells. |
| Input | `hierarchy` | Increase the contrast between leading passages and supporting marks. |
| Input | `memory` | Negative: one recurring route. Zero: local. Positive: many routes, then long courses. |
| Input | `countervoice` | Give a contrasting movement more say. Lower it if the main direction becomes difficult to follow. |
| Input | `scale` | Change how strongly large and small territories differ in their internal drawing. |
| Input | `rests` | Make room for pauses in the drawing. Check whether white passages connect, not just how much paper is visible. |
| Input | `exchange` | Allow ink to move between cells to make room for rests. Zero keeps the local allocations in place. |
| Input | `rotation` | Turn the broad movement in degrees without rotating the divisions. |
| Optional | `image` | Optional source of light and dark. Select source under tone to let it influence the ink budget. |
| Optional | `pareidolia_enabled` | Turn on to reduce the subject's hold on the print. Off keeps the amount stored but ignores it. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `print` | The direct impression. Connect to Preview Image or Save Image. To reuse these cells, branch from population instead. |
| Output | `scaffold` | Supporting structure for the drawing. Compare this view while varying the rhythm. |
| Output | `paths` | Inspect the routes along which marks develop before judging the complete impression. |
| Output | `paper_candidates` | Where white passages can develop. Compare with the final print to see which openings survive. |
| Output | `recipe` | Settings and decisions for this run. Inspect with Preview as Text. Save the workflow separately to reuse it. |

### Monochrome (experimental)

Build a black-and-white print and inspect the parent shapes, subdivisions and interior marks separately.

| Where | Name | What to do |
|---|---|---|
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `left` | First Odù group. Set mix to zero to hear it alone. |
| Input | `right` | Second Odù group. Raise mix to give this group more influence. |
| Input | `mix` | Balance the two groups. Zero favours left; one favours right. |
| Input | `orchestration_strength` | Raise the influence of the Odù field. Zero removes its instruction, not the whole drawing. |
| Input | `structure` | Choose how large shapes fit together. Compare parent_divisions before changing the marks. |
| Input | `cellularity` | Move from longer courses toward more compact cells. Compare at a fixed parent pitch. |
| Input | `morphological_variation` | Allow local differences in shape instead of applying the same proportion everywhere. |
| Input | `parent_pitch` | Increase the spacing between founding regions for larger territories. Use mark_spacing for the ink. |
| Input | `follow` | Raise to make the geometry respond more closely to changes in the subject. |
| Input | `threshold` | Low admits subtler image differences. High reserves the response for stronger contrasts. |
| Input | `collective_flow` | Raise to encourage neighbouring territories to move in related directions. |
| Input | `joints` | Allow secondary divisions along the larger courses. Turn off to compare the unbroken structure. |
| Input | `joint_spacing` | Increase the distance between secondary cuts. Enable joints first. |
| Input | `joint_emphasis` | How clearly the smaller joints read in the print. Compare with parent emphasis. |
| Input | `marks` | Choose directional strokes, contours or hatching inside the regions. |
| Input | `rhythm` | Decide whether the stroke movement carries through the family or starts again locally. |
| Input | `mark_spacing` | Increase the interval between marks without increasing the size of the parent cells. |
| Input | `parent_emphasis` | Give founding boundaries more weight than interior marks. Reduce if outlines dominate. |
| Optional | `image` | Optional subject for the field. Leave it empty to study the pattern without a photograph. |
| Output | `monochrome` | The black-and-white drawing. Compare it with the unshaded divisions to judge what the ink adds. |
| Output | `parent_divisions` | Large boundaries before the smaller joints. Compare with divisions_only. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `parent_occupation` | Inspect the distribution of ink at the parent scale before judging individual strokes. |
| Output | `interior_rhythm` | Interior movement separated from the overall print. Look for changes of direction across joints. |
| Output | `settings_json` | Inspect the settings and measurements with Preview as Text. Not a workflow file. |

## Pattern and masks

### PatternField

Generate a field of broad and fine instructions from a seed. Preview it with Field View or use it in Form Print.

| Where | Name | What to do |
|---|---|---|
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `depth` | Number of Spectre subdivision rounds. More rounds create smaller regions and take more work. |
| Input | `root_label` | Starting tile family. Keep it fixed while comparing other changes to the pattern. |
| Input | `odu_group` | Choose a family of signs. Use from_text for a repeatable reading of your text instead of a named group. |
| Input | `text` | Text for a text-derived sign pattern, not an image prompt. Choose the text option under odu_group first. |
| Input | `text_seed` | Vary the casting of the same text without changing the words. Not the sampler seed. |
| Input | `bands` | Increase the number of bands across the short side for a smaller repeating interval. |
| Input | `bend` | Raise to turn straight bands into flowing paths. Zero removes the bending displacement. |
| Output | `field` | Connect this same field to Field View and Form Print to compare the pattern alone with its response to an image. |
| Output | `coarse` | Large-scale instruction as a mask. Use field to carry the complete pattern. |
| Output | `fine` | Finer variations as a mask. Compare with coarse to see where small decisions differ. |
| Output | `lineage_tension` | Where different levels of the family disagree. This is a diagnostic mask, not a finished image. |

### FieldView

See the pattern without a subject. Compare it with Form Print to isolate what the image contributes.

| Where | Name | What to do |
|---|---|---|
| Input | `field` | Connect Pattern Field → field. Its coarse and fine masks are previews, not substitutes for the field object. |
| Input | `detail` | Increase the internal marks. Reduce to inspect the larger pattern without as much linework. |
| Input | `seams` | How strongly boundaries print. Lower it to see whether interior marks can carry the forms alone. |
| Output | `monochrome` | The black-and-white drawing. Compare it with the unshaded divisions to judge what the ink adds. |

### FormPrint

Let a subject redirect the field. Compare unshaded divisions with linework and the complete print.

| Where | Name | What to do |
|---|---|---|
| Input | `field` | Connect Pattern Field → field. Its coarse and fine masks are previews, not substitutes for the field object. |
| Input | `image` | The subject whose contours redirect the pattern. Compare divisions_only with Field View using the same field. |
| Input | `follow` | Raise to make the geometry respond more closely to changes in the subject. |
| Input | `detail` | Increase the internal marks. Reduce to inspect the larger pattern without as much linework. |
| Input | `seams` | How strongly boundaries print. Lower it to see whether interior marks can carry the forms alone. |
| Output | `monochrome` | The black-and-white drawing. Compare it with the unshaded divisions to judge what the ink adds. |
| Output | `divisions_only` | Unshaded cell boundaries. Connect Preview Image here first. Do not use this diagnostic as the sampling score. |
| Output | `linework` | Divisions plus contour ink. Compare with divisions_only to separate added lines from structural boundaries. |

### Spectre Maps

Generate region IDs, polarity and seam maps. These are construction guides, not a finished drawing.

| Where | Name | What to do |
|---|---|---|
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `depth` | Number of Spectre subdivision rounds. More rounds create smaller regions and take more work. |
| Input | `root_label` | Starting tile family. Keep it fixed while comparing other changes to the pattern. |
| Input | `boundary` | Choose the outline used to build the region maps. Compare straight and curved boundaries with the same seed. |
| Input | `tile_gap` | Open a gap between neighbouring tiles. Inspect the coverage mask for areas left outside the tiles. |
| Input | `odu_group` | Choose a family of signs. Use from_text for a repeatable reading of your text instead of a named group. |
| Input | `text` | Text for a text-derived sign pattern, not an image prompt. Choose the text option under odu_group first. |
| Input | `seed` | Keep this number fixed to repeat the arrangement while adjusting other controls. |
| Input | `coupling_mode` | Hierarchy follows descent through the tile family. Spatial uses positions in the field. |
| Input | `polarity_scale` | Choose fine signs, larger groupings or a mixture. Compare polarity with its complement. |
| Input | `group_depth` | Choose the ancestor level used for larger groups. Keep it within the available subdivision depth. |
| Optional | `fit_mode` | Cover fills the frame and may trim the field. Contain retains the full field and may leave margins. |
| Output | `region_id` | Colours label regions. Feed to Terrachroma → region_id_map without altering colours or resizing. |
| Output | `polarity` | Image showing the two sides of the pattern. Use for polarity-aware colour or seam treatment. |
| Output | `polarity_complement` | The same field with the two sides reversed. Compare against polarity. |
| Output | `seam_hard` | Sharp boundary image. Use as a precise edge reference for Crackle. |
| Output | `seam_soft` | Softened boundary image. Connect to Compose → seam_soft. |
| Output | `mask` | Coverage of the tiled area. Use it to check margins and gaps. |
| Output | `metadata` | Details of this run as text. Connect Preview as Text to inspect the record. |

### Hierarchy Masks

Separate large and small regions into opposing masks and identify where their boundaries meet.

| Where | Name | What to do |
|---|---|---|
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `depth` | Number of Spectre subdivision rounds. More rounds create smaller regions and take more work. |
| Input | `root_label` | Starting tile family. Keep it fixed while comparing other changes to the pattern. |
| Input | `boundary` | Choose the outline used to build the region maps. Compare straight and curved boundaries with the same seed. |
| Input | `tile_gap` | Open a gap between neighbouring tiles. Inspect the coverage mask for areas left outside the tiles. |
| Input | `odu_group` | Choose a family of signs. Use from_text for a repeatable reading of your text instead of a named group. |
| Input | `text` | Text for a text-derived sign pattern, not an image prompt. Choose the text option under odu_group first. |
| Input | `seed` | Keep this number fixed to repeat the arrangement while adjusting other controls. |
| Input | `coupling_mode` | Hierarchy follows descent through the tile family. Spatial uses positions in the field. |
| Input | `group_depth` | Choose the ancestor level used for larger groups. Keep it within the available subdivision depth. |
| Input | `fit_mode` | Cover fills the frame and may trim the field. Contain retains the full field and may leave margins. |
| Input | `seam_feather_px` | Soften the seam mask over more pixels. Keep narrow for a precise joint. |
| Output | `polarity_pos_mask` | Positive side of the field. Connect with its matching opposite to Ìbejì Conditioning. |
| Output | `polarity_neg_mask` | Opposite region, not a negative text prompt. Pair with polarity_pos_mask. |
| Output | `tension_mask` | Where neighbouring signs compete. Connect to Bind or a guide that concentrates changes there. |
| Output | `harmony_mask` | Where signs agree. Pair with tension_mask when binding the field to depth. |
| Output | `supertile_seam_mask` | Edges of larger tile groups. Use to treat major joints separately from fine seams. |
| Output | `heteropolar_seam_mask` | Boundaries where opposite signs meet. Use for a targeted seam treatment. |
| Output | `coarse_polarity` | Preview of the broader sign groups. Use the coarse masks for regional control. |
| Output | `control_hint` | Image guide for a compatible control path. It is not a text prompt or latent. |
| Output | `metadata` | Details of this run as text. Connect Preview as Text to inspect the record. |
| Output | `coarse_pos_mask` | Large positive territories. Connect to Bind → coarse_pos_mask. |
| Output | `coarse_neg_mask` | Large complementary territories. Compare with coarse_pos_mask before using the finer masks. |

### Bind

Use a depth image to fit the two sides of the field to the surfaces of a subject.

| Where | Name | What to do |
|---|---|---|
| Input | `depth` | Connect a depth image of the same subject and framing as the source, not a numeric subdivision count. |
| Input | `coarse_pos_mask` | Large-scale positive regions from Hierarchy Masks. These organise broad areas rather than individual strokes. |
| Input | `polarity_pos_mask` | Mask for the first side of the field. Use the positive mask, not the coloured region-ID image. |
| Input | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Input | `harmony_mask` | Areas of agreement from Hierarchy Masks. Keep it aligned with the tension mask. |
| Optional | `image` | Optional original image. Supply it alongside its depth map to help the masks follow visible edges. |
| Output | `surface_pos_mask` | Surface-aligned first side for Sample Guide. Compare with the raw polarity mask. |
| Output | `surface_neg_mask` | Surface-aligned opposite side. Use for the second regional treatment. |
| Output | `redraw_mask` | Areas selected for revision. Use where a downstream stage expects a redraw mask. |
| Output | `quiet_mask` | Areas to protect during the redraw. Connect to Sample Guide → quiet_mask. |
| Output | `metadata` | Details of this run as text. Connect Preview as Text to inspect the record. |

## Conditioning and redraw

### Ìbejì Conditioning

Give two regions different prompt instructions. Both poles belong on the positive conditioning path.

Search terms: Ìbejì, regional prompts.

| Where | Name | What to do |
|---|---|---|
| Input | `positive_pole` | First regional prompt, encoded with the sampling checkpoint's CLIP. Pair it with the other regional prompt. |
| Input | `negative_pole` | Second regional prompt, not KSampler's negative prompt. Use the same checkpoint CLIP as the first pole. |
| Input | `polarity_pos_mask` | Mask for the first side of the field. Use the positive mask, not the coloured region-ID image. |
| Input | `polarity_neg_mask` | Mask for the other side of the field. Connect the complementary output from the same source. |
| Input | `strength` | How much the two regional prompts influence their own areas. Adjust the optional seam prompt separately. |
| Input | `feather_px` | Soften the boundary between masks over this many pixels. Reduce if adjacent areas bleed into each other. |
| Input | `set_cond_area` | Mask bounds limits conditioning to the mask's bounding box. Default keeps the normal conditioning area. |
| Optional | `seam_conditioning` | Optional third encoded prompt for the boundary. Connect its matching seam mask too. |
| Optional | `seam_mask` | Mask of the shared edges. Use a seam output from the same field, not a mask covering the entire region. |
| Optional | `seam_strength` | Influence of the extra boundary prompt. Connect both seam conditioning and a seam mask first. |
| Optional | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Optional | `tension_boost` | Increase emphasis where the connected tension mask is strong. No tension mask means no local boost. |
| Output | `conditioning` | Combined regional conditioning. Feed the positive path; keep the sampler's negative prompt separate. |

### Latent Guide

Blend or redirect encoded images using polarity and tension masks before sampling.

| Where | Name | What to do |
|---|---|---|
| Input | `latent_pos` | Starting latent, usually from VAE Encode. Use the same checkpoint VAE for encoding and decoding. |
| Input | `polarity_pos_mask` | Mask for the first side of the field. Use the positive mask, not the coloured region-ID image. |
| Input | `mode` | Choose what changes before sampling. Dual blend uses two latents; regional rewrite also sets a noise mask. |
| Input | `strength` | Amount of change made to the starting latent. It does not set KSampler denoise. |
| Input | `feather_px` | Soften the boundary between masks over this many pixels. Reduce if adjacent areas bleed into each other. |
| Optional | `latent_neg` | Second latent for dual blend. Match the first latent's dimensions. Without it, dual blend falls back to polarity bias. |
| Optional | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Optional | `seam_mask` | Mask of the shared edges. Use a seam output from the same field, not a mask covering the entire region. |
| Optional | `set_noise_mask` | Tell the sampler where it may add noise. Regional rewrite and redraw field set this automatically. |
| Output | `latent` | Revised starting latent for KSampler → latent_image. Any attached noise mask travels with it. |

### Sample Guide

Guide a redraw during sampling using surface masks from Bind. For a Tessera score, use Ingrain instead.

| Where | Name | What to do |
|---|---|---|
| Input | `model` | Connect checkpoint MODEL here. Send the guided model to the sampler, not to VAE Encode. |
| Input | `surface_pos_mask` | First surface mask from Bind. It places the two influences across the subject. |
| Input | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Input | `strength` | How strongly the surface and tension masks redirect each sampling step. Zero removes the effect. |
| Input | `pole_mix` | Blend in the two regional predictions. Connect both encoded poles; using both adds sampling work. |
| Optional | `harmony_mask` | Areas of agreement from Hierarchy Masks. Keep it aligned with the tension mask. |
| Optional | `quiet_mask` | Protected areas from Bind. Use it to hold quieter regions back during the redraw. |
| Optional | `positive_pole` | First regional prompt, encoded with the sampling checkpoint's CLIP. Pair it with the other regional prompt. |
| Optional | `negative_pole` | Second regional prompt, not KSampler's negative prompt. Use the same checkpoint CLIP as the first pole. |
| Output | `model` | Connect this guided model to KSampler → model. The original model remains available for a comparison. |

### Redraw

Organise broad shapes before a redraw or recover fine detail from a reference afterwards.

| Where | Name | What to do |
|---|---|---|
| Input | `image` | Image to reorganise or refine. Use reference separately if restoring detail. |
| Input | `mode` | Organise changes the large relationships. Restore detail draws fine information from a reference. |
| Input | `strength` | How far the redraw departs from the input. Reduce it if the reference starts to dominate. |
| Optional | `reference` | Aligned detail source for restore_detail. Use the same subject and framing as image. |
| Optional | `coarse_pos_mask` | Large-scale positive regions from Hierarchy Masks. These organise broad areas rather than individual strokes. |
| Optional | `polarity_pos_mask` | Mask for the first side of the field. Use the positive mask, not the coloured region-ID image. |
| Optional | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Output | `image` | The treated image. Preview alongside the incoming image to judge the change. |

### Compose

Treat seams and cell interiors separately on an existing image. Set either profile to none to leave it alone.

| Where | Name | What to do |
|---|---|---|
| Input | `image` | The image to treat. Match the framing of its seam and polarity maps. |
| Input | `polarity` | Light and dark sides of the field from Spectre Maps. Do not substitute the region-ID colours. |
| Input | `seam_soft` | Soft boundary image from Spectre Maps. Use the one matching this composition. |
| Input | `seam_profile` | What happens along a joint: try a groove or ridge. Choose none to leave the seams untreated. |
| Input | `fill_profile` | Treatment inside the regions. Choose none to inspect the seams without an interior effect. |
| Input | `seam_strength` | Amount of the chosen boundary treatment. Select a seam profile other than none first. |
| Input | `fill_strength` | Strength inside cells. Leave at zero to isolate the boundary treatment. |
| Input | `detail_preserve` | Hold on to fine source texture when changing the broad areas of colour. |
| Optional | `tension_mask` | Where signs compete. Connect the matching tension mask to concentrate change in those areas. |
| Optional | `heteropolar_seam_mask` | Restrict the relevant seam treatment to boundaries between opposing signs. |
| Optional | `region_id` | Region colours from Spectre Maps identify cells. Keep the original values; do not grade or blur this map. |
| Output | `image` | The treated image. Preview alongside the incoming image to judge the change. |

## Surface, text and timing

### Crackle

Grow fine cracks near or away from the main seams and produce a matching height map.

| Where | Name | What to do |
|---|---|---|
| Input | `seam_edge_map` | Boundary image from Spectre Maps. Use seam_hard for a precise reference. |
| Input | `seed` | Keep this number fixed to repeat the arrangement while adjusting other controls. |
| Input | `density` | Increase to introduce more fine crack paths. |
| Input | `blur_radius` | Soften small variations before extracting lines. Raise if the result is too busy. |
| Input | `edge_threshold` | Raise to keep stronger edges and omit faint ones. Check the line map before shading. |
| Input | `line_thickness` | Width of the fine crack lines. Increase for a heavier mark. |
| Input | `seam_mode` | Avoid leaves the larger joints clear. Reinforce lets the fine lines emphasise them. |
| Input | `avoid_seams_px` | Clearance around the main seams in pixels when seam mode is avoid. |
| Input | `height_contrast` | Increase light and dark separation in the height map used for shading. |
| Output | `micro_line_map` | Fine crack drawing without surface colour. Inspect where it meets the main seams. |
| Output | `height_map` | Relief map from the fine lines. Connect to Terrachroma → height_map. |

### Terrachroma

Colour regions and shade their surface from a height map. Reduce shading for a flatter result.

| Where | Name | What to do |
|---|---|---|
| Input | `region_id_map` | Connect Spectre Maps → region_id. Each colour identifies a region, not an intended pigment. |
| Input | `height_map` | Connect Crackle → height_map for local shading. Reduce shade_strength to flatten the effect. |
| Input | `seed` | Keep this number fixed to repeat the arrangement while adjusting other controls. |
| Input | `palette_variant` | Choose a family of pigments. Hold the seed fixed to compare the same arrangement. |
| Input | `palette_strength` | How strongly the selected palette colours the surface. |
| Input | `shade_strength` | How strongly height affects light and shadow. Reduce for a flat print. |
| Input | `accent_probability` | Raise to let more areas receive an accent colour. It changes frequency, not saturation. |
| Optional | `polarity` | Light and dark sides of the field from Spectre Maps. Do not substitute the region-ID colours. |
| Optional | `polarity_strength` | How strongly the optional polarity image separates the colour treatment of the two sides. |
| Output | `surface_image` | Coloured and shaded surface. Compare with height_map to isolate the shading. |

### Narrative Maps

Turn the characters of a text into repeatable tone, position and edge maps. This does not encode a prompt.

| Where | Name | What to do |
|---|---|---|
| Input | `text` | The actual characters organise this map. It does not ask a diffusion model to illustrate the text. |
| Input | `seed` | Keep this number fixed to repeat the arrangement while adjusting other controls. |
| Input | `width` | Canvas width in pixels. Match the other maps you intend to combine. |
| Input | `height` | Canvas height in pixels. Keep the same proportions along connected branches. |
| Input | `byte_map_mode` | Scanline reads in sequence. The grid groups byte values into a square layout. |
| Input | `semantic_layout` | Choose a flowing arrangement or scatter the text-derived positions across the canvas. |
| Input | `semantic_blur_radius` | Spread each contribution across a wider area. Larger values soften local distinctions. |
| Input | `semantic_strength` | How prominently the text-derived field appears in the map. |
| Input | `edge_threshold` | Raise to keep only stronger changes in the text-derived edge map. |
| Output | `byte_luma_map` | Brightness map derived from the text bytes. Feed the matching input on Narrative Grade. |
| Output | `semantic_field_map` | Spatial field derived from text. Pair it with byte_luma_map on Narrative Grade. |
| Output | `semantic_edge_map` | Boundaries extracted from the text field. Preview before using as an edge guide. |
| Output | `metadata` | Details of this run as text. Connect Preview as Text to inspect the record. |

### Narrative Grade

Shift colour or brightness across an image with the maps from Narrative Maps.

| Where | Name | What to do |
|---|---|---|
| Input | `image` | Image to grade. Match it with the two outputs from the same Narrative Maps node. |
| Input | `byte_luma_map` | Connect the byte brightness map from Narrative Maps for the tonal part of the grade. |
| Input | `semantic_field_map` | Use the matching text-derived field to distribute the grade across the picture. |
| Input | `grade_mode` | Choose colour only, lightness only or both with a limit. Off passes the original image through. |
| Input | `strength` | Overall amount of grading. Reduce this before adjusting individual colour channels. |
| Input | `hue_strength` | How far colours shift around the colour wheel in a mode that changes colour. |
| Input | `sat_strength` | How strongly to vary colour intensity. Inactive in lightness-only mode. |
| Input | `luma_strength` | Strength of the lightness adjustment. Choose a mode that includes luminance. |
| Input | `luma_bound` | Limit the lightness shift when using the bounded colour and lightness mode. |
| Output | `graded_image` | Image after the text-driven colour or brightness adjustment. |

### Control Schedule

Set when seam, texture, text and polarity controls act during sampling. Connect their strengths and times downstream.

| Where | Name | What to do |
|---|---|---|
| Input | `seam_visibility` | Choose whether seams should read as architecture or support the underlying structure. |
| Input | `preset` | Starting balance for the control tracks. This does not recognise or select a subject. |
| Input | `prompt_priority` | Raise to give the prompt more room relative to the structural controls. |
| Input | `seam_start` | Fraction of the sampling run at which seam control begins. Zero means the first step. |
| Input | `micro_start` | When fine texture begins to influence sampling. Start later to give broad shapes a head start. |
| Output | `seam_strength` | Strength for the main joints control. Connect to the corresponding control's strength input. |
| Output | `seam_start` | Fraction of sampling at which the main joints control begins. Connect to start_percent. |
| Output | `seam_end` | Fraction of sampling at which the main joints control stops. Connect to end_percent. |
| Output | `micro_strength` | Strength for the fine texture control. Connect to the corresponding control's strength input. |
| Output | `micro_start` | Fraction of sampling at which the fine texture control begins. Connect to start_percent. |
| Output | `micro_end` | Fraction of sampling at which the fine texture control stops. Connect to end_percent. |
| Output | `narrative_strength` | Strength for the text-derived pattern control. Connect to the corresponding control's strength input. |
| Output | `narrative_start` | Fraction of sampling at which the text-derived pattern control begins. Connect to start_percent. |
| Output | `narrative_end` | Fraction of sampling at which the text-derived pattern control stops. Connect to end_percent. |
| Output | `polarity_strength` | Strength for the opposing regions control. Connect to the corresponding control's strength input. |
| Output | `polarity_start` | Fraction of sampling at which the opposing regions control begins. Connect to start_percent. |
| Output | `polarity_end` | Fraction of sampling at which the opposing regions control stops. Connect to end_percent. |
