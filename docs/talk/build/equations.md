# Equations

| Equation | LaTeX source | Slides |
|---|---|---|
| break_even | `n^{*} = \frac{F}{c_{\mathrm{SU2}} - c_{\mathrm{model}}}` | 7 |
| transfer_error | `\varepsilon = \frac{\Vert\, u_{\mathrm{fine}} - u_{\mathrm{coarse}}\, \Vert}{\Vert\, u_{\mathrm{coarse}}\, \Vert}` | 10 |
| drag_offset | `\Delta C_D = C_D^{\mathrm{fine}} - C_D^{\mathrm{coarse}}` | 12 |
| padding_rule | `P(N_J) = \frac{N_J - 1}{6}` | 16 |
| period_rule | `P(N_J) = \mathrm{round}\left(\frac{3\,(N_J - 1)}{16}\right) - 1` | 16 |
| fourier_layer | `v_{l+1} = \sigma\left( W v_l + \mathcal{F}^{-1}\left( R \cdot \mathcal{F} v_l \right) \right)` | 17 |
| near_field | `e = \sqrt{\frac{\sum_i a_i \,\Vert q_i - q^{\mathrm{t}}_i \Vert^2}{\sum_i a_i \,\Vert q^{\mathrm{t}}_i - q_\infty \Vert^2}}` | 18 |

The study guide adds these relations, each in the entry named:

- The floor: `r = \dfrac{e_{\mathrm{method}}}{e_{\mathrm{floor}}}`
- The POD baseline: `u(\mu) \approx \sum_k a_k(\mu)\,\phi_k`
- The physics-informed network: `\mathcal{L} = \mathcal{L}_{\mathrm{residual}} + \lambda\,\mathcal{L}_{\mathrm{boundary}}`
- The drag offset: `\Delta C_D(P) \approx a + b\,P,\qquad P^{*} = -\dfrac{a}{b}`
- Where the change acts: `\delta q \approx b\,\dfrac{\partial q}{\partial j}`
