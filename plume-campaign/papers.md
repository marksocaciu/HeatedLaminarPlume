# Paper coverage and benchmark conditions

The paper numbers refer to the PDF filenames in the local Thesis/Reading
directory. `plan.json` links the configured cases to those numbers.

| Paper | Campaign use |
| --- | --- |
| 3. Brodowicz and Kierkus (1966) | Priority reduced air case. The configured 0.075 mm diameter, 250 mm span and 9.75 W/m agree with the reported wire and heat input. Compare measured velocity and temperature at 1, 2, 4 and 8 cm **above the wire** where the box permits. The reduced walls change confinement. |
| 4. Fujii, Morioka and Uehara (1973) | Priority reduced air case. The paper reports a 0.2 mm wire, 156 mm span and 24 W/m. Water (60 W/m) and spindle oil (404 W/m) are extension runs. The paper reports plume motion, including swaying in oil, so steady Newton convergence alone cannot establish that the steady solution describes the observed flow. |
| 9. Deschamps and Desrayaud (1994) | Priority finite-cylinder case based on a **numerical** benchmark. The current ladder keeps diameter and heat input fixed as the box changes. See the matching conditions below. |
| 5 and 14. Forstrom and Sparrow (1967) | Extension case from the existing setup. The Forstrom ZIP provides derived profiles and integral diagnostics. |
| 6. Schorr and Gebhart (1970) | Silicone extension case from the existing setup. |
| 10 and 16. Lauriat and Desrayaud (1994) | Confined wires and cylinders. Candidate for additional benchmark conditions after parameter extraction. |
| 17. Yoshinobu et al. (1979) | Experimental instability study. Candidate for time-dependent validation. |
| 1, 2, 8 | Mörwald et al., Gebhart–Pera–Schorr and Liñán. References for plume theory, profiles and asymptotic comparisons. |
| 15, 18 | Pera–Gebhart and Wakitani. References for stability calculations. |
| 7, 11–13 | References for the Boussinesq model, cylinder heat transfer or related configurations. No corresponding setup is defined in the current campaign. |

## Matching the Deschamps–Desrayaud benchmark

The paper describes a finite cylinder with prescribed surface heat flux in a
vessel with **adiabatic sidewalls and isothermal top and bottom**. For the
square vessel with immersion depth 0.75 times the full width, the wire is
0.25 times the width above the bottom. Its reported width-based heat-input
Rayleigh number is `Ra_D = g β Q D³ / (k ν α)`, where `Q` is heat per unit
wire length and `D` is the full box width.

The current legacy ladder applies ambient temperature on all outer walls,
uses the wire heat-transfer workflow, and places the cylinder at
`H/10 + 11R`. At 10×10 cm, the current cylinder center is 17.86 mm above
the bottom, versus 25 mm for the square paper case. The seed properties and
heat input give `Ra_D ≈ 10⁶` at 10 cm full width, `8×10⁶` at 20 cm, and
`6.4×10⁷` at 40 cm. These are fixed-source domain variants. A separate
fixed-`Ra_D` reproduction would require matching the thermal boundaries,
position and imposed heat flux, scaling diameter with width if holding
`d/D` fixed, and reducing `Q` as `D⁻³`.
