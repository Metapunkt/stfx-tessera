# Artist Studio preview: decisions and limits

## Product requirement

The first workflow must produce a drawing without a photograph, model or checkpoint. The artist must be able to inspect the divisions without shading, keep a population while comparing impressions, and choose whether to reveal a subject. An attractive finish is not evidence that the underlying rhythm is resolved.

## Architecture decision: separate growth from printing

Grow owns the population. Branch its output to several Print nodes when comparing cuts. Passing an already rendered image back as a subject instead starts another construction. Keep pareidolia opt-in. Treat relief and diffusion as optional interpretations, not the house style.

For review, compare parents, unshaded divisions, direct marks and the impression. In a diffusion experiment, keep the raw decode separate from any registered second impression. Report what came from the sampler and what was reintroduced afterwards.

## What the greeting demonstrated

An earlier greeting relied on a prepared colour key. A second study extracted pen shapes from the original sketch at runtime. Removing the cell sheet changed the divisions; removing the colour score changed the print while leaving the divisions intact. Registration helped the words read, but the direct print did not independently resolve them. A third study, Midwinter, used separate typography and projected genuine fields onto ornaments. It is a composed illustration, not evidence of automatic lettering.

## Open usability questions

How long does a first useful proof take? Can an artist predict which control will change it, preserve what works and reverse an unsuccessful change? Measure these with artists before claiming that better tooltips have solved the interaction problem.
