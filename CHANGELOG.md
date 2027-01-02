# Changelog

## Unreleased

### Added

- curve speed range/energy/MAD/CV/ratio metrics;
- curve speed range/energy/MAD/CV/ratio losses;
- curve acceleration mean/max/min/variance/std metrics;
- curve acceleration mean/max/min/variance/std losses;
- curve acceleration range/energy/MAD/CV/absolute-mean metrics;
- curve acceleration range/energy/MAD/CV/absolute-mean losses;
- curve acceleration L1/L2/euclidean/max/range regularization losses;
- curve jerk mean/max/min/variance/std metrics;
- curve jerk mean/max/min/variance/std losses;
- curve jerk range/energy/MAD/CV/absolute-mean metrics;
- curve jerk range/energy/MAD/CV/absolute-mean losses;
- curve jerk L1/L2/euclidean/max/range regularization losses;
- curve snap mean/max/min/variance/std metrics;
- curve snap mean/max/min/variance/std losses;
- curve snap range/energy/MAD/CV/absolute-mean metrics;
- curve snap range/energy/MAD/CV/absolute-mean losses;
- curve snap L1/L2/euclidean/max/range regularization losses;
- curve crackle mean/max/min/variance/std metrics;
- curve crackle mean/max/min/variance/std losses;
- curve crackle range/energy/MAD/CV/absolute-mean metrics;
- curve crackle range/energy/MAD/CV/absolute-mean losses;
- curve crackle L1/L2/euclidean/max/range regularization losses;
- curve pop mean/max/min/variance/std metrics;
- curve pop mean/max/min/variance/std losses;
- curve pop range/energy/MAD/CV/absolute-mean metrics;
- curve pop range/energy/MAD/CV/absolute-mean losses;
- curve pop L1/L2/euclidean/max/range regularization losses;
- curve drop mean/max/min/variance/std metrics;
- curve drop mean/max/min/variance/std losses;
- curve drop range/energy/MAD/CV/absolute-mean metrics;
- curve drop range/energy/MAD/CV/absolute-mean losses;
- curve drop L1/L2/euclidean/max/range regularization losses;
- curve lock mean/max/min/variance/std metrics;
- curve lock mean/max/min/variance/std losses;
- curve lock range/energy/MAD/CV/absolute-mean metrics;
- curve lock range/energy/MAD/CV/absolute-mean losses;
- curve lock L1/L2/euclidean/max/range regularization losses;
- curve absolute-area/bbox-fill/chord-diagonal/length-perimeter/length-diagonal metrics;
- curve absolute-area/bbox-fill/chord-diagonal/length-perimeter/length-diagonal losses;
- curve absolute-area/bbox-fill/chord-diagonal/length-perimeter/length-diagonal regularization losses;
- curve bbox center x/y/norm, centroid-center distance, and bbox eccentricity metrics;
- curve bbox center x/norm, centroid-center distance, bbox eccentricity losses and bbox center x regularization;
- curve bbox center y/norm, centroid-center distance, eccentricity, and aspect ratio regularization losses;
- curve slope/speed skewness and kurtosis, and curvature skewness metrics;
- curve curvature kurtosis, segment length skewness/kurtosis, and turning angle skewness/kurtosis metrics;
- curve slope/speed skewness and kurtosis, and curvature skewness losses;
- curve curvature kurtosis, segment length skewness/kurtosis, and turning angle skewness/kurtosis losses;

### Tests

- 1610 graph-mode tests.

## [0.24.0] — 2026-12-26

### Added

- curve-slope L1/L2/euclidean/max/range regularization losses;
- curve-curvature L1/L2/euclidean/max/range regularization losses;
- curve signed-area, centroid-x/y/norm, and bounding-box-area metrics;
- curve signed-area, centroid-x/y/norm, and bounding-box-area regularization losses;
- curve signed-area/centroid-y/centroid-norm/bbox-area/bbox-height geometry losses;
- curve bounding-box width/height/perimeter/diagonal/aspect-ratio metrics;
- curve bounding-box width/perimeter/diagonal/aspect-ratio/center-y losses;
- curve segment-length mean/max/min/variance/std metrics;
- curve segment-length mean/max/min/variance/std losses;
- curve segment-length L1/L2/euclidean/max/range regularization losses;
- curve segment-length Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- curve segment-length range/ratio/CV/energy/MAD metrics;
- curve curvature variance/range/absolute-mean/energy/MAD metrics;
- curve curvature mean/max/min/variance/std losses;
- curve slope range/absolute-mean/energy/MAD/CV metrics;
- curve slope mean/max/min/variance/std losses;
- curve turning-angle mean/max/sum/variance/std metrics;
- curve turning-angle mean/max/sum/variance/std losses;
- curve turning-angle min/energy/MAD/CV/range metrics;
- curve turning-angle min/energy/MAD/CV/range losses;
- curve segment-angle mean/max/min/variance/std metrics;
- curve segment-angle mean/max/min/variance/std losses;
- curve segment-angle range/energy/MAD/CV/absolute-mean metrics;
- curve segment-angle range/energy/MAD/CV/absolute-mean losses;
- curve segment-angle L1/L2/euclidean/max/range regularization losses;
- curve speed mean/max/min/variance/std metrics;
- curve speed mean/max/min/variance/std losses;
- curve speed L1/L2/euclidean/max/range regularization losses;

### Tests

- 1375 graph-mode tests.

## [0.23.0] — 2026-12-23

### Added

- adversarial/generator/discriminator/Wasserstein/hinge-GAN losses;
- least-squares/relativistic/BEGAN losses;
- feature-matching/DRAGAN/WGAN/non-saturating losses;
- cycle-consistency/identity/perceptual/feature-consistency/CycleGAN losses;
- depth L1/L2/BerHu/SILog/scale-invariant losses;
- absolute/squared-relative/RMSE/log-RMSE/depth-accuracy metrics;
- endpoint/angular/magnitude/outlier/accuracy optical-flow metrics;
- flow L1/L2/endpoint/angular/magnitude losses;
- Chamfer/nearest-neighbor/earth-mover/point-cloud L1/L2 losses;
- Chamfer/nearest-neighbor-accuracy/RMSE/MAE/outlier point-cloud metrics;
- translation/rotation/pose/scale/registration-accuracy metrics;
- translation/rotation/scale/pose/registration losses;
- normal angular/accuracy/RMSE/MAE/outlier metrics;
- normal cosine/L1/L2/angular/consistency losses;
- mesh edge/face-area/perimeter/aspect-ratio/surface-area metrics;
- mesh edge/face-area/perimeter/aspect-ratio/surface-area losses;
- 3D box center/size/heading/volume/distance losses;
- 3D box center/size-RMSE/heading/volume/IoU metrics;
- 3D box surface-area/diagonal/aspect-ratio/center-RMSE/size-MAE metrics;
- 3D box surface-area/diagonal/aspect-ratio/center-L1/size-L1 losses;
- 3D box center/size/heading/volume/diagonal accuracy metrics;
- 3D IoU accuracy/outlier/MAE/RMSE/min metrics;
- 3D IoU max/variance/std plus center/size-error maxima;
- 3D IoU/GIoU/DIoU/heading-cosine/center-RMSE losses;
- 3D GIoU/DIoU/accuracy/MAE metrics;
- 3D GIoU/DIoU MAE/min/std metrics;
- rotation-matrix RMSE/MAE/orthogonality/determinant metrics;
- rotation-matrix L1/L2/orthogonality/determinant/geodesic losses;
- quaternion angular/distance/norm-error/accuracy/dot metrics;
- quaternion L1/L2/cosine/angular/norm losses;
- signal energy/RMS/crest/RMS-error/SNR metrics;
- signal L1/L2/RMSE/cosine/SNR losses;
- signal peak/average/dynamic-range/RMS-to-peak/zero-crossing metrics;
- signal gradient/smoothness/energy/peak/dynamic-range losses;
- signal positive/negative/zero-ratio/gradient-energy/smoothness metrics;
- signal MAD/variance/covariance/correlation/cosine metrics;
- histogram mean/std/entropy/skewness/kurtosis metrics;
- histogram L1/L2/cross-entropy/KL/Jensen-Shannon divergences;
- histogram L1/L2/cross-entropy/KL/Jensen-Shannon losses;
- histogram chi-square/Bhattacharyya/Hellinger/TV/overlap metrics;
- histogram chi-square/Bhattacharyya/Hellinger/TV/overlap losses;
- 2D point distance/accuracy/MAE/RMSE/outlier metrics;
- 2D point L1/L2/distance/RMSE/margin losses;
- embedding cosine/L2/centroid/pairwise-cosine metrics;
- embedding cosine/L2/centroid/pairwise/margin losses;
- embedding cosine std/max/min/centroid-norm/variance metrics;
- embedding cosine-std/max/centroid-norm/centroid-distance/variance losses;
- embedding pairwise-variance/centroid-cosine metrics;
- embedding pairwise-variance/centroid-cosine losses;
- embedding alignment/uniformity/positive-negative-similarity/gap metrics;
- embedding alignment/uniformity/positive-negative-similarity/gap losses;
- embedding retrieval precision/recall/MRR/MAP/accuracy metrics;
- embedding retrieval hit-rate/F1/MRR@k/NDCG@k/mean-rank metrics;
- embedding retrieval InfoNCE/margin/triplet/binary/separation losses;
- embedding pairwise distance mean/variance/std/max/min metrics;
- embedding pairwise distance mean/variance/std/max/min losses;
- curve length/AUC/gradient-mean/gradient-std/monotonicity metrics;
- curve slope max/min/variance and curvature mean/max metrics;
- curve curvature-std/chord-length/straightness/vertical-range/absolute-slope metrics;
- curve L1/L2/RMSE/max-error/area-error losses;
- curve MAPE/SMAPE/R2/explained-variance/MSLE losses;
- curve slope L1/L2/RMSE/cosine and curvature L1 losses;
- curve Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- curve-slope Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- curve-curvature Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- curve L1/L2/euclidean/max/range regularization losses;
- curve MAE/MSE/RMSE/MAPE/SMAPE metrics;
- curve bias/max-abs-error/R2/explained-variance/MSLE metrics;
- vector L1/L2/L-infinity norms and cosine similarity/distance metrics;
- vector L1/L2/RMSE/max-error/cosine losses;
- vector MAPE/SMAPE/R2/explained-variance/MSLE losses;
- vector angle/L1/L2/L-infinity/relative-error metrics;
- matrix Frobenius-norm/mean/std/max-abs/trace metrics;
- matrix L1/L2/Frobenius/max-error/cosine losses;
- matrix MAPE/SMAPE/R2/explained-variance/MSLE losses;
- matrix Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- matrix L1/L2/Frobenius/relative-error/cosine-similarity metrics;
- matrix diagonal/off-diagonal/symmetry/positive-ratio/negative-ratio metrics;
- matrix diagonal-std/max/min, off-diagonal-std, absolute-mean metrics;
- matrix symmetry/diagonal/off-diagonal/L1-regularization/Frobenius-regularization losses;
- matrix L2/max/range/diagonal/off-diagonal regularization losses;
- matrix diagonal-variance/range and off-diagonal max/min/range metrics;
- matrix positive/negative/zero/nonzero counts and entrywise-sum metrics;
- matrix zero/nonzero ratios, midrange, absolute-min, and range metrics;
- matrix MAE/MSE/RMSE/MAPE/SMAPE metrics;
- matrix bias/max-abs-error/R2/explained-variance/MSLE metrics;
- tensor mean/variance/std/L1-norm/L2-norm metrics;
- tensor L1/L2/RMSE/max-error/cosine losses;
- tensor MAPE/SMAPE/R2/explained-variance/MSLE losses;
- tensor L1/L2/Frobenius/relative-error/cosine-similarity metrics;
- tensor max/min/range/absolute-mean/positive-ratio metrics;
- tensor positive/negative/zero/nonzero counts and absolute-max metrics;
- tensor negative/zero/nonzero ratios, absolute-min, and midrange metrics;
- tensor MAE/MSE/RMSE/MAPE/SMAPE metrics;
- tensor bias/max-abs-error/R2/explained-variance/MSLE metrics;
- point-cloud pairwise distance mean/variance/std/max/min metrics;
- point-cloud centroid-norm/spread/radius/bounding-box metrics;
- point-cloud nearest/farthest neighbor mean/min/max metrics;
- point-cloud pairwise distance mean/variance/std/max/min losses;
- point-cloud centroid-norm/spread/radius/bounding-box losses;
- point-cloud nearest/farthest neighbor mean/min/max losses;
- tensor L1/L2/Frobenius/max/range regularization losses;
- tensor Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- vector L1/L2/euclidean/max/range regularization losses;
- vector Huber/pseudo-Huber/log-cosh/Charbonnier/pinball losses;
- vector positive/negative/zero/nonzero counts and absolute-max metrics;
- vector sum/range/absolute-mean/positive-ratio/negative-ratio metrics;
- vector MAE/MSE/RMSE/MAPE/SMAPE metrics;
- vector bias/max-abs-error/R2/explained-variance/MSLE metrics;

### Fixed

- embedding row normalization now broadcasts correctly for non-square `[N, D]`
  embeddings;

### Tests

- 1235 graph-mode tests.

## [0.22.0] — 2026-12-11

### Added

- Jaccard, focal Tversky, sensitivity/specificity, and balanced BCE losses;
- token/sequence/masked/balanced/top-k token accuracy metrics;
- cross-entropy/perplexity/bits-per-token and label-smoothed losses;
- zoom, fit, square-pad, and explicit crop helpers;
- Tukey, Andrews, Fair, Cauchy, and Geman-McClure robust losses;
- CTC loss/greedy decoding plus edit-distance/error-rate metrics;
- CTC beam search/decode dispatcher and normalized/thresholded sequence metrics;
- box IoU/accuracy/center/corner/DIoU metrics;
- constant/reflect/symmetric padding plus size/aspect-ratio padding;
- exponential/cosine/polynomial/inverse-time/piecewise learning-rate schedules;
- learning-rate, plateau, warmup, cosine, and CSV TensorBoard callbacks;
- forecast bias/Theil U/Durbin-Watson/lag autocorrelation/tracking-signal metrics;
- distillation, soft-target, feature, attention, and relational losses;
- categorical dice/Jaccard/Tversky/focal-Tversky/sensitivity losses;
- categorical dice/Jaccard/Tversky/sensitivity/specificity metrics;
- affine/perspective transforms with translation/rotation/affine matrices;
- BPR, hinge-rank, RankNet, listwise-softmax, and soft-NDCG losses;
- NT-Xent, Barlow Twins, and VICReg self-supervised losses;
- ordinal binary/MSE/CORAL/earth-mover/CE losses;
- Rand/pairwise-F1/adjusted-Rand/homogeneity/completeness clustering metrics;
- V-measure/Fowlkes-Mallows/Calinski-Harabasz/Davies-Bouldin/silhouette metrics;
- CosFace/ArcFace/SphereFace/angular-softmax/center losses;
- macro/weighted precision/recall and micro-F1 metrics;
- multilabel micro/weighted precision/recall/F1 metrics;
- stable BCE, class-balanced BCE, asymmetric focal, soft-margin, focal-BCE losses;
- multilabel specificity/balanced-accuracy/prevalence/class-accuracy/FPR metrics;
- multilabel NPV/FDR/FOR/markedness/informedness metrics;
- prediction-interval coverage/width/penalty/score/error metrics;
- quantile/pinball/CRPS/WIS/quantile-calibration metrics;
- demographic/equal-opportunity/equalized-odds/predictive-parity/disparate-impact metrics;
- accuracy/FPR/FNR/treatment-equality/NPV group-difference metrics;
- balanced-softmax/class-balanced-focal/weighted cross-entropy losses;
- symmetric/generalized/Taylor/normalized/bi-tempered cross-entropy losses;
- keypoint distance/accuracy/PCK/visibility/recall metrics;
- NME/failure-rate/per-keypoint/OKS/visible-count metrics;
- keypoint L1/L2/distance/wing/OKS losses;
- keypoint Huber/log-cosh/pseudo-Huber/Charbonnier/Geman-McClure losses;
- gram/content/style/transfer/color style losses;

### Tests

- 690 graph-mode tests.

## [0.21.0] — 2026-12-07

### Added

- image color-space conversions (RGB/HSL/Lab/XYZ/Luv) and image-quality
  metrics (MAE/RMSE/SAM/ERGAS/SCC);
- Transformer building blocks: positional encodings, masking, feed-forward,
  encoder/decoder blocks, multi-head/cross attention, and a full transformer;
- recurrent cells and layers: RNN/LSTM/GRU cells, simple RNN/LSTM/GRU,
  deep and bidirectional variants;
- sequence masking helpers and masked softmax/mean/max;
- IoU-family losses (IoU, alpha-IoU, DIoU, CIoU, EIoU);
- retrieval/calibration/segmentation metrics: precision/recall/hit-rate at k,
  average precision, MRR, Brier/NLL, ECE/MCE/calibration curves, pixel
  accuracy, mean Dice, frequency-weighted IoU, and mean specificity.

### Tests

- 500 addons tests passing.

## [0.20.0] — 2026-12-05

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

## [0.19.0] — 2026-12-05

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

## [0.18.0] — 2026-12-05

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
- sinusoidal/learned positional encodings, padding masks, and relative biases;
- feed-forward, transformer encoder blocks/stacks, and token-position embeddings;
- masked/cross attention and transformer decoder/encoder-decoder stacks;
- HSL/LAB color conversions and luminance helper;
- RNN/LSTM/GRU cells plus simple RNN and LSTM sequence layers;
- GRU, bidirectional, dispatcher, and stacked recurrent layers;
- CIELUV color conversions for RGB, XYZ, and Lab;
- sequence/padding masks with masked softmax, mean, and max layers;
- MAE/RMSE, SAM, ERGAS, and SCC image similarity metrics;
- precision/recall/hit-rate/AP/MRR retrieval metrics;
- Brier/NLL and expected/maximum calibration error metrics with curves;
- IoU, Alpha-IoU, DIoU, CIoU, and EIoU bounding-box losses;
- pixel/mean accuracy, mean dice, frequency-weighted IoU, and specificity metrics;
- 500 graph-mode tests.

## 0.17.0

- Snake periodic activation with configurable frequency;
- TLU layer with learned thresholds and optional affine slopes;
- PolynomialCrossing layer with full-rank or low-rank Deep & Cross projection;
- `sharpness` image helper using the PIL smoothing kernel and blend factor;
- Yogi adaptive optimizer with sign/tanh second-moment updates and optional
  proximal regularization;
- 80 graph-mode tests.

## 0.16.0

- Poincare normalization layer for projecting slices into the unit ball;
- bilinear image resize with configurable pixel-center and corner alignment;
- area image resize with source-pixel averaging;
- HSV saturation adjustment helper for RGB images;
- MovingAverage optimizer wrapper with averaged-weight assignment targets;
- 75 graph-mode tests.

## 0.15.0

- precision-at-recall operating-point metric;
- recall-at-precision operating-point metric;
- ConditionalGradient optimizer with the Frobenius-norm constraint;
- `rotate` image transform with per-image angles and configurable fill modes;
- random HSV color augmentation in YIQ space with seeded ranges;
- 70 graph-mode tests.

## 0.14.0

- binary ROC/PR AUC with configurable thresholds, summation methods, and
  logits;
- sensitivity-at-specificity and specificity-at-sensitivity operating-point
  metrics;
- NoisyDense layer with factorised or independent Gaussian noise and optional
  noise removal;
- `translate` image transform with nearest/bilinear interpolation, fill modes,
  constant fill values, and per-image translations;
- 66 graph-mode tests.

## 0.13.0

- binary hinge loss with configurable margin and `none`, `mean`, and `sum`
  reductions;
- KL divergence loss over last-axis probability distributions, with finite
  handling for zero labels and predictions;
- precision and recall metrics with binary thresholding and macro, micro, or
  weighted multiclass averages;
- `sobel_edges` image helper with reflected padding and per-channel `[dy, dx]`
  edge maps;
- 60 graph-mode tests.

## 0.12.0

- N-pairs loss and multilabel N-pairs loss with stable softmax cross entropy;
- semi-hard triplet loss with `L2`, `squared-L2`, and `angular` distance
  metrics;
- filter response normalization layer with optional learned epsilon;
- Hamming loss and Hamming distance metrics for multiclass and multilabel
  inputs;
- `mean_filter2d` for rank-2, rank-3, and rank-4 images, including even filter
  sizes;
- 55 graph-mode tests.

## 0.11.0

- pinball/quantile loss with `none`, `mean`, and `sum` reductions;
- sigmoid focal cross entropy with `alpha`, `gamma`, `from_logits`, and
  reduction options;
- multilabel confusion matrix metric with per-class `[[TN, FP], [FN, TP]]`
  matrices;
- `median_filter2d` for rank-2, rank-3, and rank-4 images, including even filter
  sizes;
- stochastic depth layer with training/inference and seeded Bernoulli behavior;
- 49 graph-mode tests.

## 0.10.0

- LazyAdam optimizer with lazy moment and weight updates;
- stable `log_cosh` loss with `none`, `mean`, and `sum` reductions;
- `mean_iou` metric for integer and one-hot class inputs;
- `gaussian_filter2d` image helper;
- Maxout layer;
- multiclass `f1_score` with macro, micro, and weighted averages;
- multiclass `cohen_kappa` with linear and quadratic weights;
- register Poisson and quantization layers at module load time;
- 42 tests.

## 0.9.0

- WeightDecay optimizer wrapper;
- Poisson layer;
- fake-quantization layer;
- 26 tests.

## 0.8.0

- image helpers.
