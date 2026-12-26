# tensorflow-lua-addons 0.24.0

- curve geometry: signed-area, centroid-x/y/norm, and bounding-box-area
  metrics, regularization losses, and geometry losses
  (signed-area/centroid-y/centroid-norm/bbox-area/bbox-height); curve bounding-box
  width/height/perimeter/diagonal/aspect-ratio metrics and
  width/perimeter/diagonal/aspect-ratio/center-y losses;
- curve segment length: mean/max/min/variance/std metrics and losses;
  L1/L2/euclidean/max/range regularization losses;
  Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses; range/ratio/CV/energy/MAD
  metrics;
- curve curvature: mean/max/min/variance/std losses and
  variance/range/absolute-mean/energy/MAD metrics; L1/L2/euclidean/max/range
  regularization losses;
- curve slope: mean/max/min/variance/std losses and
  range/absolute-mean/energy/MAD/CV metrics; L1/L2/euclidean/max/range
  regularization losses;
- curve turning angle: mean/max/sum/variance/std metrics and losses;
  min/energy/MAD/CV/range metrics and losses;
- curve segment angle: mean/max/min/variance/std metrics and losses;
  range/energy/MAD/CV/absolute-mean metrics and losses;
  L1/L2/euclidean/max/range regularization losses;
- curve speed: mean/max/min/variance/std metrics and losses; L1/L2/euclidean/max/
  range regularization losses;
- 1375 graph-mode tests.

# tensorflow-lua-addons 0.23.0

- GAN losses: adversarial, generator, discriminator, Wasserstein, hinge,
  least-squares, relativistic, BEGAN, feature-matching, DRAGAN, WGAN,
  non-saturating, cycle-consistency, identity, perceptual,
  feature-consistency, and CycleGAN;
- depth losses: L1, L2, BerHu, SILog, and scale-invariant; depth metrics:
  absolute, squared-relative, RMSE, log-RMSE, and depth-accuracy;
- optical-flow: endpoint, angular, magnitude, outlier, and accuracy metrics,
  plus flow L1/L2/endpoint/angular/magnitude losses;
- point clouds: Chamfer, nearest-neighbor, earth-mover, and L1/L2 losses;
  Chamfer, nearest-neighbor-accuracy, RMSE, MAE, and outlier metrics; and
  point-cloud pairwise distance, centroid-norm, spread, radius,
  bounding-box, and nearest/farthest neighbor metrics and losses;
- pose and geometry: translation, rotation, pose, scale, and
  registration-accuracy metrics and losses; normal angular, accuracy, RMSE,
  MAE, and outlier metrics and cosine/L1/L2/angular/consistency losses; mesh
  edge, face-area, perimeter, aspect-ratio, and surface-area metrics and
  losses;
- 3-D boxes and IoU: center, size, heading, volume, distance, diagonal,
  surface-area, and aspect-ratio losses and metrics; 3-D IoU, GIoU, and DIoU
  accuracy, outlier, MAE, RMSE, min, max, variance, std, and heading-cosine
  losses and metrics; rotation-matrix RMSE, MAE, orthogonality, determinant,
  L1/L2, and geodesic metrics and losses; quaternion angular, distance,
  norm-error, accuracy, dot, L1/L2, cosine, and norm metrics and losses;
- signal: energy, RMS, crest, RMS-error, SNR, peak, average, dynamic-range,
  RMS-to-peak, zero-crossing, gradient, smoothness, energy, peak, and
  positive/negative/zero-ratio/gradient-energy/smoothness metrics and
  L1/L2/RMSE/cosine/SNR/peak/average/dynamic-range/gradient/smoothness/
  positive/negative/zero-ratio/gradient-energy/smoothness losses; signal
  MAD, variance, covariance, correlation, and cosine metrics;
- histograms: mean, std, entropy, skewness, and kurtosis metrics; L1, L2,
  cross-entropy, KL, Jensen-Shannon, chi-square, Bhattacharyya, Hellinger, TV,
  and overlap divergences, metrics, and losses;
- 2-D points and embeddings: distance, accuracy, MAE, RMSE, outlier metrics
  and L1/L2/distance/RMSE/margin losses; embedding cosine/L2/centroid/
  pairwise-cosine metrics and losses; embedding cosine std/max/min/
  centroid-norm/variance metrics and cosine-std/max/centroid-norm/
  centroid-distance/variance losses; embedding pairwise-variance and
  centroid-cosine metrics and losses; embedding alignment, uniformity,
  positive-negative-similarity, and gap metrics and losses; embedding
  retrieval precision/recall/MRR/MAP/accuracy and hit-rate/F1/MRR@k/NDCG@k/
  mean-rank metrics; embedding retrieval InfoNCE/margin/triplet/binary/
  separation losses; embedding pairwise distance mean/variance/std/max/min
  metrics and losses;
- curves: length, AUC, gradient-mean, gradient-std, monotonicity, slope
  max/min/variance, curvature mean/max, curvature-std, chord-length,
  straightness, vertical-range, and absolute-slope metrics; curve L1/L2/
  RMSE/max-error/area-error/MAPE/SMAPE/R2/explained-variance/MSLE losses;
  curve slope L1/L2/RMSE/cosine and curvature L1 losses; curve and
  curve-slope/curve-curvature Huber, pseudo-Huber, log-cosh, Charbonnier, and
  pinball losses; curve L1/L2/euclidean/max/range regularization losses;
  curve MAE/MSE/RMSE/MAPE/SMAPE and bias/max-abs-error/R2/
  explained-variance/MSLE metrics;
- vectors: L1/L2/L-infinity norms and cosine similarity/distance metrics;
  L1/L2/RMSE/max-error/cosine losses; MAPE/SMAPE/R2/explained-variance/MSLE
  losses; angle/L1/L2/L-infinity/relative-error metrics; L1/L2/euclidean/max/
  range regularization losses; Huber/pseudo-Huber/log-cosh/Charbonnier/
  pinball losses; positive/negative/zero/nonzero counts and absolute-max
  metrics; sum/range/absolute-mean/positive-ratio/negative-ratio metrics; and
  MAE/MSE/RMSE/MAPE/SMAPE and bias/max-abs-error/R2/explained-variance/MSLE
  metrics;
- matrices: Frobenius-norm/mean/std/max-abs/trace metrics; L1/L2/Frobenius/
  max-error/cosine losses; MAPE/SMAPE/R2/explained-variance/MSLE losses;
  Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses; L1/L2/Frobenius/
  relative-error/cosine-similarity metrics; diagonal/off-diagonal/symmetry/
  positive-ratio/negative-ratio metrics; diagonal-std/max/min, off-diagonal-std,
  and absolute-mean metrics; symmetry/diagonal/off-diagonal/L1-regularization/
  Frobenius-regularization losses; L2/max/range/diagonal/off-diagonal
  regularization losses; diagonal-variance/range and off-diagonal max/min/
  range metrics; positive/negative/zero/nonzero counts and entrywise-sum
  metrics; zero/nonzero ratios, midrange, absolute-min, and range metrics;
  MAE/MSE/RMSE/MAPE/SMAPE metrics; and bias/max-abs-error/R2/
  explained-variance/MSLE metrics;
- tensors: mean/variance/std/L1-norm/L2-norm metrics; L1/L2/RMSE/max-error/
  cosine losses; MAPE/SMAPE/R2/explained-variance/MSLE losses; L1/L2/
  Frobenius/relative-error/cosine-similarity metrics; max/min/range/
  absolute-mean/positive-ratio metrics; positive/negative/zero/nonzero counts
  and absolute-max metrics; negative/zero/nonzero ratios, absolute-min, and
  midrange metrics; MAE/MSE/RMSE/MAPE/SMAPE metrics; bias/max-abs-error/R2/
  explained-variance/MSLE metrics; L1/L2/Frobenius/max/range regularization
  losses; and Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- fixed: embedding row normalization now broadcasts correctly for non-square
  `[N, D]` embeddings;
- 1235 graph-mode tests.

# tensorflow-lua-addons 0.22.0

- sequence and categorical losses/metrics: Jaccard, focal Tversky,
  sensitivity/specificity, balanced BCE, categorical dice/Jaccard/Tversky,
  macro/weighted precision/recall, micro-F1, multilabel precision/recall/F1,
  and multilabel NPV/FDR/FOR/markedness/informedness;
- CTC loss with greedy and beam-search decoding, edit-distance and error-rate
  metrics, and normalized/thresholded sequence metrics;
- cross-entropy variants: label-smoothed, balanced-softmax, class-balanced
  focal, weighted, symmetric, generalized, Taylor, normalized, and bi-tempered,
  plus perplexity and bits-per-token;
- robust losses: Tukey, Andrews, Fair, Cauchy, Geman-McClure, Huber, log-cosh,
  pseudo-Huber, and Charbonnier;
- ranking and retrieval: BPR, hinge-rank, RankNet, listwise-softmax, soft-NDCG,
  NT-Xent, Barlow Twins, and VICReg;
- face and embedding losses: CosFace, ArcFace, SphereFace, angular-softmax,
  and center loss;
- keypoint support: distance/accuracy/PCK/visibility metrics, NME, failure rate,
  OKS, and L1/L2/distance/wing/OKS losses;
- clustering, calibration, and fairness metrics: Rand, pairwise-F1,
  adjusted-Rand, homogeneity, completeness, V-measure, Fowlkes-Mallows,
  Calinski-Harabasz, Davies-Bouldin, silhouette, prediction-interval coverage,
  quantile/pinball/CRPS/WIS, and demographic/equal-opportunity/equalized-odds/
  predictive-parity/disparate-impact group differences;
- forecasting metrics: forecast bias, Theil U, Durbin-Watson, lag
  autocorrelation, and tracking signal;
- image and geometry helpers: zoom, fit, square-pad, explicit crop,
  constant/reflect/symmetric padding, size/aspect-ratio padding, and
  affine/perspective transforms;
- learning-rate schedules and callbacks: exponential, cosine, polynomial,
  inverse-time, piecewise, plateau, warmup, and CSV TensorBoard logging;
- style and distillation losses, plus ordinal binary/MSE/CORAL/earth-mover/CE;
- 690 graph-mode tests.

# tensorflow-lua-addons 0.21.0

- image color-space conversions (RGB/HSL/Lab/XYZ/Luv) and quality metrics
  (MAE, RMSE, SAM, ERGAS, SCC);
- Transformer layers: positional encodings, masks, feed-forward blocks,
  encoder/decoder stacks, multi-head/cross attention and a combined model;
- RNN/LSTM/GRU cells, simple/deep/bidirectional recurrent layers;
- sequence masking and masked softmax/mean/max;
- IoU-family losses and retrieval/calibration/segmentation metrics;
- 500 addons tests passing.

# tensorflow-lua-addons 0.20.0

Architecture release: pooling, convolution, attention, normalization, and
merge layers, plus the activation, regularizer, constraint, initializer,
and CRF/text additions accumulated since 0.17.0.

- Sparsemax layer for sparse simplex projections along a selected axis;
- adaptive average and max 2D pooling layers;
- adaptive average and max 1D pooling layers;
- adaptive average and max 3D pooling layers;
- NetVLAD aggregation layer;
- MaxUnpooling2D layer;
- trainable-frequency Snake layer wrapper;
- GELU and SpatialPyramidPooling2D layers;
- ESN recurrent layer with fixed reservoir;
- multi-head scaled dot-product attention layer;
- RMS, unit, standardization, and local-response normalization layers;
- hard sigmoid, softsign, softplus, ELU, and SELU activations;
- relu6, leaky ReLU, exponential, softmax, and log-softmax activations;
- Gaussian noise/dropout, dropout, activity regularization, and rescaling layers;
- L1, L2, orthogonal, and total-variation regularizers;
- max-norm, unit-norm, non-negative, min-max, and radial weight constraints;
- 2D max/average/global pooling and flatten layers;
- zeros, ones, constant, random-normal, and truncated-normal initializers;
- Glorot, He, and LeCun initializers;
- uniform, identity, orthogonal, and variance-scaling initializers;
- permute, repeat-vector, reshape, up-sampling, and zero-padding layers;
- elastic-net, group-lasso, unit/max-norm, and smoothness regularizers;
- add, subtract, multiply, average, and concatenate merge layers;
- CRF scoring, log-likelihood, and Viterbi decoding helpers;
- spatial 1D/2D/3D and alpha dropout layers;
- minimum-norm, max-abs, non-positive, interval-clip, and L2-ball constraints;
- CRF log-norm/constrained decoding and sequence mask/reverse/padding utilities;
- image preprocessing layers for cropping, flipping, resizing, and rotation;
- trainable CRF layer and random color-adjustment layers;
- random translation/shear/gamma/invert/solarize preprocessing layers;
- 1D/3D max/average/global pooling layers;
- 1D/2D/3D cropping and 1D/3D zero-padding layers;
- global average/max pooling for 1D and 3D tensors plus rank-generic variants;
- dense, embedding, activation, softmax, and batch-normalization layers;
- 1D/2D convolution, depthwise, separable, and transposed-convolution layers;
- 3D convolution/transposed convolution and 1D/3D up-sampling layers;
- basic relu/sigmoid/tanh/linear/hard-swish activation wrappers;
- scaled/dot/additive attention helpers and causal masks;
- 435 graph-mode tests.

Compatibility: requires `tensorflow-lua >= 3.0`, validated against tag
`v3.0.0`. 0.18.0-0.20.0 together clear the Unreleased backlog accumulated
after 0.17.0 (97 feature entries over the three releases); the README
parity table lists the remaining TensorFlow Addons gaps.

# tensorflow-lua-addons 0.19.0

Training and evaluation release: losses, metrics, optimizer wrappers,
callbacks, and gradient utilities accumulated since 0.17.0.

- AdamW and SGDW decoupled weight-decay optimizers;
- geometric and harmonic mean metrics;
- `class_id` selection for precision, recall, and F1 score;
- lifted structured loss;
- weighted kappa loss;
- sparsemax loss from logits;
- dependency-free TQDMProgressBar callback;
- RectifiedAdam, Adamax, and RMSprop optimizers;
- SGDW momentum/Nesterov and nuclear-norm ConditionalGradient support;
- binary, categorical, sparse, and top-k accuracy metrics;
- regression and binary cross-entropy losses;
- categorical, sparse categorical, Poisson, cosine, and categorical-hinge losses;
- EarlyStopping, History, ModelCheckpoint, LambdaCallback, and ProgbarLogger callbacks;
- confusion-count and specificity metrics;
- sensitivity, false-positive/negative, predictive-value, and balanced-accuracy metrics;
- regression error metrics;
- squared hinge, Huber, log-loss, and categorical focal losses;
- Adam, Nadam, Adagrad, Adadelta, and Momentum optimizer wrappers;
- predictive-value, discovery/omission, prevalence, and accuracy metrics;
- dice, Jaccard, likelihood-ratio, and diagnostic-odds metrics;
- CenteredRMSprop, ProximalAdagrad, Ftrl, AMSGrad, and Lion optimizer wrappers;
- crossentropy, KL-divergence, and Poisson metrics;
- gradient clipping, EMA, accumulation, and apply-gradients utilities;
- image quality metrics for MSE, PSNR, SSIM, UQI, and NCC;
- max/median error, explained variance, and Poisson/gamma deviance metrics;
- image-quality MSE/PSNR/SSIM/UQI/NCC metrics;
- Gaussian/Laplace/Cauchy NLL and Tweedie/gamma deviance losses;
- concordance, adjusted R², SMAPE/MdAPE, and Kendall tau metrics;
- macro multilabel accuracy/precision/recall/F1/Jaccard metrics;
- Charbonnier, SSIM/PSNR, total-variation, and gradient-difference losses;
- 435 graph-mode tests.

Compatibility: unchanged from 0.18.0 — requires `tensorflow-lua >= 3.0`
and is validated against tag `v3.0.0`.

# tensorflow-lua-addons 0.18.0

Image pipeline release: projective transforms, warping, color-space
conversions, filters, morphology, and deterministic/random augmentations.

- generic projective `transform` image helper with configurable output shape;
- `cutout` image mask with explicit per-image centers and fill values;
- `random_cutout` image mask with seeded per-image centers;
- `adjust_hue` image color helper;
- `blend` image helper with interpolating and extrapolating factors;
- `adjust_hsv_in_yiq` color adjustment helper;
- `compose_transforms` helper for projective transform composition;
- `angles_to_projective_transforms` helper for rotation matrices;
- `adjust_gamma` and `adjust_contrast` image helpers;
- RGB/HSV and RGB/grayscale conversion helpers;
- `dense_image_warp` bilinear flow warping helper;
- translation-to-projective-transform helper;
- flat-transform/matrix conversion helpers;
- horizontal and vertical image shear helpers;
- random brightness, contrast, saturation, and hue augmentation helpers;
- random image crop helper;
- bicubic resize and normalized crop-and-resize image helpers;
- bounding-box pad/crop and centered resize/crop image helpers;
- YUV and YIQ color-space conversion helpers;
- histogram-equalization image helper;
- random flip, rotate, translate, and shear image augmentation helpers;
- random gamma, invert, solarize, posterize, and equalize image helpers;
- box-blur, sharpen, emboss, edge-detect, and motion-blur image filters;
- dilation, erosion, morphological-gradient, threshold, and invert image helpers;
- exact transpose/quarter-turn and random 90-degree image rotations;
- YCbCr, YPbPr, and XYZ color-space conversions;
- Gaussian, salt-and-pepper, speckle, and Poisson noise augmentation plus contrast stretching;
- deterministic solarize/posterize, mixup, cutmix, and region-erasing image helpers;
- Laplacian/Prewitt/Scharr edge filters plus high-pass and unsharp-mask helpers;
- 435 graph-mode tests.

Compatibility: the rockspec now requires `tensorflow-lua >= 3.0`, the
baseline validated by this release against tag `v3.0.0`. tensorflow-lua
3.0.0 keeps the documented 2.8.0 API (it is a superset), so no addon code
changes were needed; the floor records the tested major and replaces the
stale `>= 0.8` range.

Packaging: the rockspec now installs `tensorflow_addons.text` alongside the
other modules. Earlier rockspecs omitted it even though `init.lua` requires
it, which broke a LuaRocks install of the top-level module.

# tensorflow-lua-addons 0.17.0

- Snake periodic activation with configurable frequency;
- TLU layer with learned thresholds and optional affine slopes;
- PolynomialCrossing layer with full-rank or low-rank Deep & Cross projection;
- `sharpness` image helper using the PIL smoothing kernel and blend factor;
- Yogi adaptive optimizer with sign/tanh second-moment updates and optional
  proximal regularization;
- 80 graph-mode tests.
