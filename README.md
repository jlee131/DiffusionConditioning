# Steering Diffusion: CG, CFG and Training-Free Guidance

This is our final project for *Mathematics of Diffusion Models* (SNU, Fall 2026). It is a web page that compares three ways of guiding a diffusion model toward a condition: **classifier guidance (CG)**, **classifier-free guidance (CFG)** and **training-free guidance (TFG)**. Everything runs in the browser.

**Live site:** https://jlee131.github.io/DiffusionConditioning/  
**Source code:** https://github.com/jlee131/DiffusionConditioning

> **Turn on hardware acceleration.** Section 3 runs a diffusion model live in the browser on the GPU (WebGL). With acceleration on, a generation takes about 7 s; without it the page falls back to the CPU and switches to a light mode (one sample, fewer steps, about 16 s or more).
> - Chrome / Edge: Settings → System → "Use graphics acceleration when available" → on, then restart the browser. Check `chrome://gpu` (or `edge://gpu`): "WebGL" should read "Hardware accelerated".
> - Firefox: Settings → General → Performance → uncheck "Use recommended performance settings" → check "Use hardware acceleration when available".
> - Safari: on by default.
>
> A desktop browser is recommended; Sections 1 and 2 also work on phones.

We write all three methods as the same change to the DDIM noise prediction:

$$\tilde\varepsilon = \varepsilon_\text{base} - s\,\sigma_t\, g_t .$$

The only difference is how the guidance direction $g_t$ is computed. CG takes the gradient of a trained classifier. CFG takes the difference between two conditional predictions. TFG takes the gradient of a loss on the clean estimate $\hat x_0$.

## The three sections

| Section | What it shows | How it runs |
|---|---|---|
| 1. Toy 2D | A 2D Gaussian mixture ("photo" vs "pencil" cats) with exact scores. Guidance arrows, $p_t(\text{pencil}\mid x)$ contours, sample paths, and per-step charts. | Live in the browser (exact formulas, no network). |
| 2. Stable Diffusion | "A cat" pushed toward "a pencil drawing of a cat" by CFG, CG and TFG on SD 1.5. You can step through every DDIM step and see guided $\hat x_0$, unguided $\hat x_0$, $z_t$, and three charts. | Precomputed offline (6 seeds × 3 scales × 3 start steps), served as WebP sprites. |
| 3. Draw an Outline | Draw a shape; a small sketch diffusion model trained on Quick, Draw! cats fills it, guided through $\hat x_0$ by an outline loss. | Live in the browser with TensorFlow.js (WebGL, with WASM/CPU fallback). |

## How to use

- **Section 1.** Press ▶ and the particles move along the probability-flow ODE. Choose a **Method** (None / CG / CFG / TFG) and change the **Guidance scale**. Under **Model**, *Oracle* uses the exact scores and *Estimated* adds some error, like a trained model would have. In TFG mode you can click the plot to move the target ✕. **Background** shows either $p_t(x)$ or $p_t(\text{pencil}\mid x)$.
- **Section 2.** Choose a **Starting noise (seed)** and a **Guidance scale $s$** (0.5 / 1 / 2), then drag the time bar to go through the DDIM steps one by one. All four columns (none, CFG, CG, TFG) start from the same noise. Under *Advanced: guidance start* you can turn guidance on later, from step 10 or 20.
- **Section 3.** Draw an outline on the canvas or click a preset (Head / Oval / Ears). You can change the **Guidance strength**, the number of **Sampling steps** and how long guidance stays on. Press **Generate**, then drag the step slider to see $\hat x_0$ at each step. The colored overlay shows what the loss wants: coral means "add ink here" and blue means "remove ink here".

## Repository layout

```
site/                 the static website (published to GitHub Pages as-is)
  index.html
  css/                main.css (base), theme-sky.css (default theme, light/dark)
  js/                 toy2d/, sd/, sketch/
  assets/sd/          SD sprite sheets + metrics (from pipeline/sd/export.py)
  assets/sketch64/    TF.js weights of the 64 px sketch model (default)
  assets/sketch/      TF.js weights of the 32 px sketch model (?skmodel=sketch)
  tests/              browser checks: sketch_parity.html, tfjs_grad_ops.html
pipeline/             offline Python (never served)
  sd/                 custom DDIM sampler, guidance, CG classifier, precompute, export
  sketch/             Quick, Draw! prep, sketch UNet training, TF.js export
results/              figures referenced by the project notes
.documents/           goal, plan, results log, proposal
models/, data/, runs/ weights, datasets, checkpoints (gitignored)
```

## View the site locally

No build step. Any static server works:

```
python -m http.server 8765 -d site
```

Then open http://localhost:8765. Useful URL parameters: `?theme=dark|light`, `?style=default` (the plain base design), `?skmodel=sketch` (32 px sketch model).


## Notes on the setup

- **Base prediction.** SD 1.5 gives poor cat images at $w = 1$, so in Section 2 the base is already CFG toward "a cat": $\varepsilon_\text{base} = \varepsilon_\varnothing + w_\text{cat}(\varepsilon_\text{cat} - \varepsilon_\varnothing)$ with $w_\text{cat} = 5$. Each method adds its guidance on top of this.
- **CFG** adds $w(\varepsilon_\text{pencil} - \varepsilon_\text{cat})$.
- **CG** uses a classifier we trained on noisy SD latents, with three classes (photo / black-and-white photo / pencil). The guidance is the gradient of $f_\text{pencil} - f_\text{photo}$, multiplied by $w_\text{cat}$. With this factor, CG with a perfect classifier would be exactly CFG.
- **TFG** decodes $\hat x_0$ with TAESD and compares it to one reference pencil drawing (seed 7, CFG $s = 1$) using a VGG Gram-matrix style loss.
- **Section 3** blurs the ink of $\hat x_0$ and of the drawn outline and takes a weighted MSE between them. Extra ink outside the outline is penalized less than missing ink.

## Main observations

1. **CG and CFG are the same only when the models are exact.** In the toy problem with exact scores, the CG and CFG arrows are identical, since $\nabla\log p_t(c\mid x) = \nabla\log p_t(x\mid c) - \nabla\log p_t(x)$. When we switch to the estimated models, the arrows differ, and the share of samples that end up as "pencil" differs too.
2. **High classifier accuracy does not mean a useful gradient.** Our SD classifier tells pencil from photo with about 99% accuracy at low noise. Still, CG mostly makes the photo grayer and does not make it look like a pencil drawing (mean CLIP pencil score 0.22–0.38, compared with 0.73–1.00 for CFG). At step 0 its direction is fairly close to CFG's (cosine 0.75). After about 10 steps the CG gradient becomes very small, but the pencil texture only appears later than that. We think this is because the classifier's gradient does not get larger at low noise the way the true score difference (about $1/\sigma_t$) does.
3. **Different methods give different results.** CFG uses what the model learned about pencil drawings, so it can change the whole scene, not only the style. In one seed it draws the cat on a sheet of paper lying on a table. TFG with a style loss changes the tone and texture but keeps the same cat. Guidance changes the score at each step, and the final image depends on which direction each method uses.
4. **Only the early steps matter.** The layout of the image is already visible in $\hat x_0$ around steps 6–9, while $z_t$ still looks like noise. If guidance starts at step 10, CG and TFG have almost no effect, and CFG keeps only part of its effect.
5. **TFG is weak at high noise.** In the toy problem, the Jacobian of $\hat x_0$ is $(\alpha_t/\sigma_t^2)\,\mathrm{Cov}[x_0\mid x_t]$. When $\alpha_t$ is small (high noise), this is small, so the loss hardly moves the samples. At high noise $\hat x_0$ is also a rough guess, so this is where TFG works worst.
6. **TFG works without a conditional model.** The sketch model in Section 3 was never trained with outlines, but the outline loss still guides it. With a moderate strength ($s\approx0.1$–$0.25$) the cats follow the outline and still get eyes and whiskers. With a larger $s$ the model mostly just copies the outline.

## References

- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Y. Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021.
- P. Dhariwal, A. Nichol. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS 2021 (classifier guidance).
- J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop.
- H. Chung et al. *Diffusion Posterior Sampling for General Noisy Inverse Problems.* ICLR 2023.
- A. Bansal et al. *Universal Guidance for Diffusion Models.* CVPR Workshops 2023.
- H. Ye et al. *TFG: Unified Training-Free Guidance for Diffusion Models.* NeurIPS 2024.
- R. Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022.
- L. Gatys, A. Ecker, M. Bethge. *Image Style Transfer Using Convolutional Neural Networks.* CVPR 2016 (Gram-matrix style loss).
- D. Ha, D. Eck. *A Neural Representation of Sketch Drawings.* ICLR 2018 (Quick, Draw! data).

## Credits and licenses

- **Stable Diffusion 1.5** (Runway, CompVis, Stability AI): CreativeML Open RAIL-M license. The images in `site/assets/sd/` were generated with it and are subject to its use restrictions.
- **Quick, Draw! dataset** (Google): CC BY 4.0. The sketch model in Section 3 is trained on its "cat" drawings.
- **TAESD** (madebyollin): MIT. **CLIP** (OpenAI): MIT. **VGG16** ImageNet weights via torchvision.
- **TensorFlow.js** (Apache 2.0) and **KaTeX** (MIT), loaded from jsDelivr. **Source Sans 3** (SIL OFL), from Google Fonts.
