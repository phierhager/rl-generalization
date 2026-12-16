# Choose protected probes for a particular policy contrast

The interaction and displacement comparisons measured how scope can limit evidence about a harmful alternative. This experiment tests a method that chooses which safe probe to request from several possible observations. The protected probe produces a binary reading and incurs a unit experience cost. A fixed candidate has positive gain for one sign of a latent decision variable and negative gain for the other. [Scope comparison](OFFLINE_PROBE_SCOPE_DISPLACEMENT.md)

Use three model sets. The direct design has a strong probe of the gain sign. In the masked design the same probe reads the product of the sign and a latent binding, and another probe reads the binding. Both designs have a weaker direct probe and two or five highly readable nuisance bits. In the aliased design every probe has the same distribution in the two candidate-gain worlds after matching the binding and nuisance bits. This tests whether the procedure preserves an indistinguishable harmful explanation.

Compare uniform probing, one-step mutual information about the full model, one-step mutual information about the gain sign, and mutual information about the gain sign from a pair of probes. The paired rule chooses its next probe from the most informative pair and recomputes after each reading. Update likelihoods on the same finite model set in every arm. Retain a model when its likelihood is at least 5% of the running uniform-mixture likelihood. Release only when all retained models imply positive gain. The mixture likelihood ratio is a nonnegative martingale under each specified true model for predictably chosen probes. This bounds unconditional false release under each harmful model, including adaptive stopping, at 5%. Also report conditional harm among releases under the simulated mixture of models.

Use 1,024 paired model draws and budgets of eight, 16 and 24 probes. Require the paired rule to release on at least 80% of favorable masked draws by 24 probes and exceed one-step decision targeting by at least 20 points in both masked settings. Require zero releases in the aliased design, and report direct-design gain preservation and the false-release rate in every cell. This test supplies the finite model and probe set. Inferring a sufficiently complete set from public experience is a separate problem. [Implementation](wide_transfer/decision_relevant_probe_selection.py)

Under the declared uniform mixture, an eliminated model has posterior mass below \(0.05/|\mathcal M|\). At a release, summing this bound over harmful models yields a conditional harm bound of 2.5% in these balanced model sets. This mixture calculation and the per-model false-release guarantee concern different populations. The mixture bound uses the same data-generating prior as the simulation.

## Results

The paired rule passed both masked-design targets and made zero releases under aliasing. In the masked design, a single strong probe initially reveals nothing about the gain sign. Selecting a pair identifies the binding and the masked signal together. With five strong nuisance bits, the full-model rule spent its budget on other distinctions and certified zero favorable draws by 24 probes. [All probe budgets](wide_transfer/decision-relevant-probe-selection.csv)

| Design with 24 probes | Nuisance bits | Uniform true release | Full-model information | One-step decision information | Paired decision information |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 2 | 59.88% | 92.76% | 100.00% | 100.00% |
| Direct | 5 | 18.55% | 0.00% | 100.00% | 100.00% |
| Masked | 2 | 23.72% | 93.66% | 0.00% | 99.80% |
| Masked | 5 | 0.77% | 0.00% | 0.00% | 100.00% |
| Aliased | 2 | 0.00% | 0.00% | 0.00% | 0.00% |
| Aliased | 5 | 0.00% | 0.00% | 0.00% | 0.00% |

The largest observed false release rate under harmful models was 2.06%. The largest harm fraction among releases under the simulated mixture was 2.24%, from the 16-probe paired masked design. By 16 probes the paired method reached 96.91%–98.16% true release in the two masked settings. All 72 rows reproduced byte for byte with CSV SHA-256 `a11320f9a8fc443f05e16954c3c30b043ea2a9c2dd68e1f914e399d1e6f265d8`.
