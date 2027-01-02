# tensorflow-lua-addons

[![❤ Sponsor on GitHub](https://img.shields.io/badge/%E2%9D%A4%20Sponsor-GitHub-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Mateus-M-Reis)

Additional activations, losses, metrics, layers, callbacks, optimizers, and
image/text helpers for
[`tensorflow-lua`](https://github.com/numeric-lua/tensorflow-lua), modeled
after TensorFlow Addons.

This is a 0.24.0 parity subset, not yet a complete TensorFlow Addons port.
See the parity table below for what exists today.

## Install

```sh
luarocks --lua-version=5.1 install tensorflow-lua-addons
```

The package depends on `tensorflow-lua >= 3.0` and requires a local
libtensorflow installation.

## API

```lua
local tf = require("tensorflow")
local tfa = require("tensorflow_addons")

local activation = tfa.activations.gelu(graph, input, "gelu")
local hard_sigmoid = tfa.activations.hard_sigmoid(graph, input)
local elu = tfa.activations.elu(graph, input, 1.0)
local selu = tfa.activations.selu(graph, input)
local relu6 = tfa.activations.relu6(graph, input)
local leaky = tfa.activations.leaky_relu(graph, input, 0.2)
local probabilities = tfa.activations.softmax(graph, input)
local periodic = tfa.activations.snake(graph, input, 1)
local loss = tfa.losses.focal(graph, labels, predictions, { gamma = 2 })
local l2_penalty = tfa.regularizers.l2(graph, weight, { factor = 0.01 })
local group_penalty = tfa.regularizers.group_lasso(graph, weight,
  { groups = 4, factor = 0.01, input_shape = { 8, 16 } })
local constrained = tfa.constraints.max_norm(graph, weight, 2, { axis = 0 })
local clipped_weight = tfa.constraints.clip(graph, weight, -0.5, 0.5)
local unit_ball = tfa.constraints.project_l2_ball(graph, weight, 1)
local initial = tfa.initializers.random_normal({ 8, 16 },
  { mean = 0, stddev = 0.05, seed = 1 })
local xavier = tfa.initializers.glorot_uniform({ 8, 16 }, { seed = 2 })
local he = tfa.initializers.he_normal({ 8, 16 }, { seed = 3 })
local orthogonal = tfa.initializers.orthogonal({ 8, 8 }, { seed = 4 })
local scaled = tfa.initializers.variance_scaling({ 8, 16 },
  { scale = 2, mode = "fan_in", distribution = "normal", seed = 5 })
local mse = tfa.losses.mean_squared_error(graph, labels, predictions)
local bce = tfa.losses.binary_crossentropy(graph, labels, predictions,
  { from_logits = false })
local cce = tfa.losses.categorical_crossentropy(graph, one_hot_labels, logits,
  { from_logits = true })
local poisson = tfa.losses.poisson(graph, counts, rates)
local huber = tfa.losses.huber(graph, labels, predictions, { delta = 1.0 })
local categorical_focal = tfa.losses.categorical_focal_crossentropy(graph,
  one_hot_labels, logits, { from_logits = true })
local robust_loss = tfa.losses.log_cosh(graph, labels, predictions)
local quantile_loss = tfa.losses.pinball(graph, labels, predictions,
  { tau = 0.1 })
local focal_ce = tfa.losses.sigmoid_focal_crossentropy(graph, labels,
  predictions, { alpha = 0.25, gamma = 2 })
local box_loss = tfa.losses.giou(graph, boxes, predicted_boxes)
local hinge = tfa.losses.hinge(graph, signed_labels, predictions,
  { margin = 1 })
local kl = tfa.losses.kl_divergence(graph, label_distribution,
  predicted_distribution, { reduction = "sum_over_batch_size" })
local lifted = tfa.losses.lifted(graph, class_ids, embeddings)
local kappa_loss = tfa.losses.weighted_kappa(graph, one_hot_labels, scores,
  { num_classes = 4 })
local sparse_loss = tfa.losses.sparsemax(graph, logits, one_hot_labels)
local binary_acc = tfa.metrics.binary_accuracy(graph, predictions, labels)
local true_positives = tfa.metrics.true_positives(graph, predictions, labels)
local specificity = tfa.metrics.specificity(graph, predictions, labels)
local balanced = tfa.metrics.balanced_accuracy(graph, predictions, labels)
local rmse = tfa.metrics.root_mean_squared_error(graph, labels, predictions)
local accuracy = tfa.metrics.accuracy(graph, predictions, labels)
local max_error = tfa.metrics.max_error(graph, labels, predictions)
local image_psnr = tfa.metrics.psnr(graph, image, reference)
local rank_agreement = tfa.metrics.kendall_tau(graph, labels, predictions,
  { input_shape = { 16 } })
local multilabel_score = tfa.metrics.multilabel_f1(graph, labels, predictions)
local retrieval_score = tfa.metrics.precision_at_k(graph, relevance, scores, 10,
  { input_shape = { 16, 100 } })
local calibration = tfa.metrics.expected_calibration_error(graph, labels,
  probabilities, { bins = 15 })
local segmentation_score = tfa.metrics.mean_dice(graph, masks, predictions,
  { num_classes = 21 })
local token_score = tfa.metrics.token_accuracy(graph, token_labels, logits,
  { input_shape = { 8, 32, 1000 } })
local dice = tfa.metrics.dice_coefficient(graph, predictions, labels)
local bce_metric = tfa.metrics.binary_crossentropy(graph, labels, predictions)
local categorical_acc = tfa.metrics.categorical_accuracy(graph, predictions,
  one_hot_labels)
local sparse_acc = tfa.metrics.sparse_categorical_accuracy(graph, predictions,
  labels)
local top_k_acc = tfa.metrics.top_k_categorical_accuracy(graph, predictions,
  one_hot_labels, { k = 3 })
local metric = tfa.metrics.f1_score(graph, predictions, labels)
local precision = tfa.metrics.precision(graph, predicted_classes, labels,
  { average = "macro", num_classes = 3 })
local recall = tfa.metrics.recall(graph, predicted_classes, labels,
  { average = "macro", num_classes = 3 })
local macro_f1 = tfa.metrics.f1_score(graph, predicted_classes, one_hot_labels,
  { average = "macro", num_classes = 3 })
local iou = tfa.metrics.mean_iou(graph, predicted_classes, labels,
  { num_classes = 3 })
local kappa = tfa.metrics.cohen_kappa(graph, confusion_matrix,
  { weights = "quadratic" })
local mlcm = tfa.metrics.multilabel_confusion_matrix(graph, predictions, labels,
  3)
local hamming = tfa.metrics.hamming_loss(graph, predictions, labels,
  { mode = "multiclass", threshold = 0.5 })
local auc = tfa.metrics.auc(graph, predictions, labels, { curve = "ROC" })
local sensitivity = tfa.metrics.sensitivity_at_specificity(graph, predictions,
  labels, 0.9)
local specificity = tfa.metrics.specificity_at_sensitivity(graph, predictions,
  labels, 0.9)
local precision_at_recall = tfa.metrics.precision_at_recall(graph, predictions,
  labels, 0.8)
local recall_at_precision = tfa.metrics.recall_at_precision(graph, predictions,
  labels, 0.8)
local class_precision = tfa.metrics.precision(graph, scores, one_hot_labels,
  { class_id = 1 })
local geometric = tfa.metrics.geometric_mean(graph, values)
local harmonic = tfa.metrics.harmonic_mean(graph, values)
local npairs = tfa.losses.npairs_loss(graph, class_ids, similarity_matrix)
local semihard = tfa.losses.triplet_semihard_loss(graph, class_ids, embeddings,
  { margin = 1, distance_metric = "L2" })
local frn = tfa.layers.filter_response_normalization(graph, input,
  { input_shape = { 8, 8, 8, 16 } })
local layer = tfa.layers.group_normalization(graph, input, 4,
  { input_shape = { 8, 8, 16 } })
local maxout = tfa.layers.maxout(graph, input, 2)
local ball = tfa.layers.poincare_normalize(graph, input, { axis = 1 })
local thresholded = tfa.layers.tlu(graph, input, { input_shape = { 8, 16 } })
local crossed = tfa.layers.polynomial_crossing(graph, x0, x,
  { input_shape = { 8, 16 } })
local sparse = tfa.layers.sparsemax(graph, input, { input_shape = { 8, 16 } })
local adaptive = tfa.layers.adaptive_average_pooling_2d(graph, image, 4,
  { input_shape = { 1, 8, 8, 16 } })
local adaptive_1d = tfa.layers.adaptive_average_pooling_1d(graph, sequence, 4,
  { input_shape = { 1, 16, 8 } })
local adaptive_3d = tfa.layers.adaptive_average_pooling_3d(graph, volume, 2,
  { input_shape = { 1, 4, 4, 4, 8 } })
local vlad = tfa.layers.netvlad(graph, frames, 8,
  { input_shape = { 1, 16, 32 } })
local unpooled = tfa.layers.max_unpooling_2d(graph, pooled, mask,
  { pool_size = { 2, 2 }, strides = { 2, 2 } })
local snake_layer = tfa.layers.snake(graph, input, { frequency = 1 })
local gelu_layer = tfa.layers.gelu(graph, input, { name = "gelu_layer" })
local pyramid = tfa.layers.spatial_pyramid_pooling_2d(graph, image, { 1, 2, 3 },
  { input_shape = { 1, 8, 8, 16 } })
local reservoir = tfa.layers.esn(graph, sequence, 32,
  { input_shape = { 1, 16, 8 }, return_sequences = true })
local attention = tfa.layers.multi_head_attention(graph, sequence, sequence,
  sequence, { query_shape = { 1, 16, 8 }, num_heads = 4, key_dim = 8 })
local rms = tfa.layers.rms_normalization(graph, input)
local standardized = tfa.layers.standardize(graph, input)
local noisy = tfa.layers.noisy_dense(graph, input, 32,
  { input_shape = { 8, 16 } })
local depth = tfa.layers.stochastic_depth(graph, shortcut, residual,
  { survival_probability = 0.5, training = true })
local noisy_input = tfa.layers.gaussian_noise(graph, input,
  { input_shape = { 8, 16 }, stddev = 0.1 })
local dropped = tfa.layers.dropout(graph, input,
  { input_shape = { 8, 16 }, rate = 0.2, training = true })
local normalized_image = tfa.layers.rescaling(graph, image,
  { scale = 1 / 255, offset = 0 })
local pooled_image = tfa.layers.max_pool2d(graph, image, 2)
local flat_features = tfa.layers.flatten(graph, features,
  { input_shape = { 8, 16, 4 } })
local repeated = tfa.layers.repeat_vector(graph, features, 4,
  { input_shape = { 8, 16 } })
local upsampled = tfa.layers.up_sampling2d(graph, image, 2,
  { input_shape = { 1, 8, 8, 3 } })
local merged = tfa.layers.add(graph, { left_features, right_features })
local joined = tfa.layers.concatenate(graph, { left_features, right_features },
  { axis = -1 })
local spatially_dropped = tfa.layers.spatial_dropout2d(graph, feature_map,
  { input_shape = { 8, 16, 16, 32 }, rate = 0.2, training = true })
local resized_image = tfa.layers.resizing(graph, image, 128, 128,
  { input_shape = { 1, 256, 256, 3 } })
local flipped_image = tfa.layers.random_flip(graph, image,
  { input_shape = { 1, 256, 256, 3 }, training = true })
local crf_layer = tfa.layers.crf(graph, emissions, 5,
  { input_shape = { 2, 8, 16 } })
local pooled_sequence = tfa.layers.max_pool1d(graph, sequence, 2,
  { input_shape = { 8, 16, 32 } })
local cropped_volume = tfa.layers.cropping3d(graph, volume, 1,
  { input_shape = { 1, 16, 16, 16, 32 } })
local padded_sequence = tfa.layers.zero_padding1d(graph, sequence, 2,
  { input_shape = { 8, 16, 32 } })
local sequence_summary = tfa.layers.global_avg_pool1d(graph, sequence,
  { input_shape = { 8, 16, 32 } })
local projection = tfa.layers.dense(graph, features, 64,
  { input_shape = { 8, 16 }, activation = "gelu" })
local normalized = tfa.layers.batch_normalization(graph, features,
  { input_shape = { 8, 16 }, training = true })
local convolved = tfa.layers.conv2d(graph, image, 32, 3,
  { input_shape = { 1, 64, 64, 3 }, padding = "SAME", activation = "relu" })
local upsampled_features = tfa.layers.conv2d_transpose(graph, convolved.output,
  16, 3, { input_shape = { 1, 64, 64, 32 }, strides = 2 })
local volumetric = tfa.layers.conv3d(graph, volume, 8, 3,
  { input_shape = { 1, 16, 16, 16, 4 } })
local repeated_steps = tfa.layers.up_sampling1d(graph, sequence, 2,
  { input_shape = { 8, 16, 32 } })
local attended = tfa.layers.scaled_dot_product_attention(graph, query, key,
  value, { input_shape = { 2, 8, 16 } })
local positions = tfa.layers.sinusoidal_positional_encoding(graph, 8, 16)
local encoded = tfa.layers.transformer_encoder(graph, embedded,
  { input_shape = { 2, 8, 16 }, num_heads = 4, layers = 2 })
local transformed = tfa.layers.transformer(graph, encoder_input,
  decoder_input, { encoder_input_shape = { 2, 8, 16 },
    decoder_input_shape = { 2, 6, 16 }, num_heads = 4 })
local recurrent = tfa.layers.lstm(graph, sequence, 32,
  { input_shape = { 2, 8, 16 } })
local bidirectional = tfa.layers.bidirectional_lstm(graph, sequence, 32,
  { input_shape = { 2, 8, 16 } })
local mask = tfa.layers.sequence_mask(graph, lengths, 8)
local translated_image = tfa.layers.random_translation(graph, image,
  { input_shape = { 1, 256, 256, 3 }, max_dx = 16, max_dy = 16,
    training = true })
local blurred = tfa.image.gaussian_filter2d(graph, image,
  { filter_shape = { 3, 3 }, sigma = 1 })
local median = tfa.image.median_filter2d(graph, image,
  { filter_shape = { 3, 3 }, padding = "REFLECT" })
local mean = tfa.image.mean_filter2d(graph, image,
  { filter_shape = { 3, 3 }, padding = "REFLECT" })
local edges = tfa.image.sobel_edges(graph, image,
  { input_shape = { 1, 8, 8, 3 } })
local shifted = tfa.image.translate(graph, image, { 2, 0 },
  { interpolation = "bilinear" })
local rotated = tfa.image.rotate(graph, image, math.pi / 4,
  { interpolation = "bilinear" })
local recolored = tfa.image.random_hsv_in_yiq(graph, image,
  { max_delta_hue = 0.1, lower_saturation = 0.8, upper_saturation = 1.2 })
local muted = tfa.image.adjust_saturation(graph, image, 0.5)
local hued = tfa.image.adjust_hue(graph, image, 0.25)
local hsv = tfa.image.adjust_hsv_in_yiq(graph, image, 0.1, 1.1, 0.9)
local gamma = tfa.image.adjust_gamma(graph, image, 0.8, 1)
local contrasted = tfa.image.adjust_contrast(graph, image, 1.2)
local hsv_image = tfa.image.rgb_to_hsv(graph, image)
local gray_image = tfa.image.rgb_to_grayscale(graph, image)
local yuv_image = tfa.image.rgb_to_yuv(graph, image)
local yiq_image = tfa.image.rgb_to_yiq(graph, image)
local equalized = tfa.image.equalize(graph, image,
  { input_shape = { 1, 8, 8, 3 } })
local warped = tfa.image.dense_image_warp(graph, image, flow)
local transformed = tfa.image.transform(graph, image,
  { 1, 0, 0, 0, 1, 0, 0, 0 })
local composed = tfa.image.compose_transforms(graph,
  { { 1, 0, 1, 0, 1, 0, 0, 0 }, { 1, 0, 1, 0, 1, 0, 0, 0 } })
local angle_rows = tfa.image.angles_to_projective_transforms(graph,
  math.pi / 4, 8, 8)
local translation_rows = tfa.image.translations_to_projective_transforms(
  graph, { 2, 1 })
local transform_matrix = tfa.image.flat_transforms_to_matrices(graph,
  translation_rows)
local flat_rows = tfa.image.matrices_to_flat_transforms(graph,
  transform_matrix)
local sheared_x = tfa.image.shear_x(graph, image, 0.25)
local sheared_y = tfa.image.shear_y(graph, image, 0.25)
local random_bright = tfa.image.random_brightness(graph, image, 0.1)
local random_contrast = tfa.image.random_contrast(graph, image, 0.8, 1.2)
local random_saturation = tfa.image.random_saturation(graph, image, 0.8, 1.2)
local random_hue = tfa.image.random_hue(graph, image, 0.05)
local random_crop = tfa.image.random_crop(graph, image, { 4, 4 })
local cut = tfa.image.cutout(graph, image, { 4, 4 }, { 8, 8 })
local random_cut = tfa.image.random_cutout(graph, image, { 4, 4 })
local small = tfa.image.bilinear_resize(graph, image, 4, 4)
local pooled = tfa.image.area_resize(graph, image, 4, 4)
local bicubic = tfa.image.resize_bicubic(graph, image, 4, 4)
local crops = tfa.image.crop_and_resize(graph, image, { { 0, 0, 1, 1 } }, { 0 },
  { 4, 4 })
local padded_box = tfa.image.pad_to_bounding_box(graph, image, 2, 2, 16, 16,
  { input_shape = { 1, 8, 8, 3 } })
local cropped_box = tfa.image.crop_to_bounding_box(graph, image, 2, 2, 4, 4,
  { input_shape = { 1, 8, 8, 3 } })
local fitted = tfa.image.resize_with_pad(graph, image, 12, 12,
  { input_shape = { 1, 8, 8, 3 } })
local center = tfa.image.central_crop(graph, image, 0.5,
  { input_shape = { 1, 8, 8, 3 } })
local random_flip = tfa.image.random_flip_left_right(graph, image,
  { training = true, seed = 1 })
local random_rotation = tfa.image.random_rotate(graph, image,
  { input_shape = { 1, 8, 8, 3 }, min_angle = -0.2, max_angle = 0.2 })
local random_gamma = tfa.image.random_gamma(graph, image,
  { min_gamma = 0.8, max_gamma = 1.2 })
local posterized = tfa.image.random_posterize(graph, image, { bits = 4 })
local blurred_image = tfa.image.box_blur(graph, image,
  { input_shape = { 1, 8, 8, 3 } })
local dilated = tfa.image.dilate2d(graph, image, 3)
local binary = tfa.image.threshold(graph, image, { threshold = 0.5 })
local rotated = tfa.image.rotate90(graph, image)
local random_turn = tfa.image.random_rotate90(graph, image, { training = true })
local ycbcr = tfa.image.rgb_to_ycbcr(graph, image)
local xyz = tfa.image.rgb_to_xyz(graph, image)
local noisy_image = tfa.image.add_gaussian_noise(graph, image, 0.05)
local tags, best = tfa.text.crf_decode(graph, emissions, transition,
  lengths, { input_shape = { 2, 8, 5 } })
local mask = tfa.text.sequence_mask(graph, lengths, 8)
local stretched = tfa.image.contrast_stretch(graph, image)
local quality = tfa.image.ssim(graph, image, reference,
  { max_value = 1.0 })
local mixed = tfa.image.mixup(graph, image, other_image, { lambda = 0.5 })
local edges = tfa.image.scharr(graph, image,
  { input_shape = { 1, 64, 64, 3 } })
local lightness = tfa.image.luminance(graph, image)
local luv = tfa.image.rgb_to_luv(graph, image)
local spectral_angle = tfa.image.sam(graph, image, reference,
  { input_shape = { 1, 64, 64, 3 } })
local zoomed = tfa.image.zoom(graph, image, 1.5,
  { input_shape = { 1, 64, 64, 3 } })
local sharpened = tfa.image.sharpness(graph, image, 0.5)
local mixed = tfa.image.blend(graph, image, other_image, 0.5)
local conditional = tfa.optimizers.ConditionalGradient(graph, loss, { weight },
  { learning_rate = 0.01, lambda_ = 0.01 })
local yogi = tfa.optimizers.Yogi(graph, loss, { weight },
  { learning_rate = 0.01 })
local adamw = tfa.optimizers.AdamW(graph, loss, { weight },
  { learning_rate = 0.001, weight_decay = 0.004 })
local sgdw = tfa.optimizers.SGDW(graph, loss, { weight },
  { learning_rate = 0.01, weight_decay = 0.004, momentum = 0.9 })
local radam = tfa.optimizers.RectifiedAdam(graph, loss, { weight },
  { learning_rate = 0.001 })
local adam = tfa.optimizers.Adam(graph, loss, { weight },
  { learning_rate = 0.001 })
local nadam = tfa.optimizers.Nadam(graph, loss, { weight },
  { learning_rate = 0.001 })
local lion = tfa.optimizers.Lion(graph, loss, { weight },
  { learning_rate = 0.0001 })
local clipped, norm = tfa.optimizers.clip_by_norm(graph, gradient, 1.0)
local adamax = tfa.optimizers.Adamax(graph, loss, { weight },
  { learning_rate = 0.002 })
local rmsprop = tfa.optimizers.RMSprop(graph, loss, { weight },
  { learning_rate = 0.001 })
local moving = tfa.optimizers.MovingAverage(tfa.optimizers.LAMB,
  { average_decay = 0.99 })
local lazy = tfa.optimizers.LazyAdam(graph, loss, { weight },
  { learning_rate = 0.001 })
local optimizer = tfa.optimizers.Lookahead(tfa.optimizers.LAMB,
  { sync_period = 5, slow_step_size = 0.5, learning_rate = 0.001 })
local progress = tfa.callbacks.TQDMProgressBar()
local early_stop = tfa.callbacks.EarlyStopping({ monitor = "loss",
  patience = 3 })
local history = tfa.callbacks.History()
local checkpoint = tfa.callbacks.ModelCheckpoint("checkpoint-{epoch}")
```

### Activations

- `gelu` (tanh approximation)
- `swish`
- `mish`
- `lisht`
- `tanhshrink`
- `snake`
- `hard_sigmoid`
- `softsign`
- `softplus`
- `elu`
- `selu`
- `relu6`
- `leaky_relu`
- `exponential`
- `softmax`
- `log_softmax`
- `relu`
- `sigmoid`
- `tanh`
- `linear`
- `hard_swish`

`snake(graph, input, frequency, name, dtype)` implements the periodic Snake
activation `x + (1 - cos(2 * frequency * x)) / (2 * frequency)`. Frequency may
be a Lua number or a scalar graph tensor.

`hard_sigmoid`, `softsign`, `softplus`, `elu`, and `selu` expose the standard
Keras/TensorFlow activation formulas. `elu` accepts an optional `alpha` before
`name`; `selu` uses the standard scale and alpha constants.

`relu6`, `leaky_relu`, `exponential`, `softmax`, and `log_softmax` provide the
remaining common Keras activation wrappers. `leaky_relu` accepts an optional
`alpha` (default `0.2`) before `name`.

### Regularizers

- `l1`
- `l2`
- `l1_l2`
- `orthogonal`
- `total_variation`
- `elastic_net`
- `group_lasso`
- `unit_norm_penalty`
- `max_norm_penalty`
- `smoothness`

`l1`, `l2`, and `l1_l2` return scalar weight penalties with `options.factor`
(or `options.l1`/`options.l2`). `orthogonal` penalizes deviations from an
identity Gram matrix for rank-2 weights, and `total_variation` sums absolute
neighbor differences for rank-1/rank-2 tensors. `orthogonal` and
`total_variation` require `options.input_shape`. `elastic_net` blends L1/L2
with `l1_ratio`; `group_lasso` sums group norms; `unit_norm_penalty` and
`max_norm_penalty` penalize norm deviations; `smoothness` penalizes neighboring
differences.

### Initializers

- `zeros`
- `ones`
- `constant`
- `random_normal`
- `truncated_normal`
- `glorot_uniform`
- `glorot_normal`
- `he_uniform`
- `he_normal`
- `lecun_uniform`
- `lecun_normal`
- `random_uniform`
- `identity`
- `orthogonal`
- `variance_scaling`

`zeros`, `ones`, and `constant` build nested Lua tables for variable
initialization. `random_normal` and `truncated_normal` accept `mean`, `stddev`,
`seed`, and (for truncated) `limit`. The Glorot, He, and LeCun initializers
derive their bounds from fan-in/fan-out and accept `options.seed`.
`random_uniform` takes `minval`/`maxval`; `identity` requires a square matrix;
`orthogonal` performs Gram-Schmidt orthogonalization; and `variance_scaling`
supports `fan_in`, `fan_out`, `fan_avg`, and uniform/normal distributions.

### Constraints

- `max_norm`
- `unit_norm`
- `non_neg`
- `min_max_norm`
- `radial`
- `min_norm`
- `max_abs`
- `non_pos`
- `clip`
- `project_l2_ball`

`max_norm`, `unit_norm`, and `min_max_norm` constrain norms along
`options.axis` (default `0`). `non_neg` clips negative weights and `radial`
normalizes rank-2 rows to unit length. `min_norm` scales rows up to a minimum,
`max_abs` and `clip` bound magnitudes, `non_pos` removes positive weights, and
`project_l2_ball` projects norms onto a radius.

### Losses

- `focal`
- `dice`
- `tversky`
- `triplet`
- `contrastive`
- `giou`
- `log_cosh`
- `hinge`
- `kl_divergence`
- `pinball`
- `sigmoid_focal_crossentropy`
- `npairs_loss`
- `npairs_multilabel_loss`
- `triplet_semihard_loss`
- `lifted`
- `weighted_kappa`
- `sparsemax`
- `mean_squared_error`
- `mean_absolute_error`
- `mean_absolute_percentage_error`
- `mean_squared_logarithmic_error`
- `binary_crossentropy`
- `categorical_crossentropy`
- `sparse_categorical_crossentropy`
- `poisson`
- `cosine_similarity`
- `categorical_hinge`
- `squared_hinge`
- `huber`
- `log_loss`
- `categorical_focal_crossentropy`
- `sparse_categorical_focal_crossentropy`
- `gaussian_nll`
- `laplace_nll`
- `cauchy_nll`
- `tweedie`
- `gamma`
- `charbonnier`
- `ssim`
- `psnr`
- `total_variation`
- `gradient_difference`
- `iou`
- `alpha_iou`
- `diou`
- `ciou`
- `eiou`
- `jaccard`
- `focal_tversky`
- `sensitivity`
- `specificity`
- `balanced_crossentropy`
- `label_smoothed_crossentropy`
- `sparse_label_smoothed_crossentropy`
- `tukey_biweight`
- `andrews_wave`
- `fair`
- `cauchy`
- `geman_mcclure`
- `ctc`
- `distillation`
- `soft_target_crossentropy`
- `feature_distillation`
- `attention_transfer`
- `relational_distillation`
- `categorical_dice`
- `categorical_jaccard`
- `categorical_tversky`
- `categorical_focal_tversky`
- `categorical_sensitivity`
- `bpr`
- `hinge_rank`
- `ranknet`
- `listwise_softmax`
- `soft_ndcg`
- `nt_xent`
- `barlow_twins`
- `vicreg_invariance`
- `vicreg_variance`
- `vicreg_covariance`
- `ordinal_binary`
- `ordinal_mse`
- `coral`
- `earth_mover`
- `ordinal_ce`
- `cosface`
- `arcface`
- `sphereface`
- `angular_softmax`
- `center`
- `bce_with_logits`
- `class_balanced_bce`
- `asymmetric_focal`
- `multilabel_soft_margin`
- `focal_bce`
- `balanced_softmax`
- `class_balanced_focal`
- `weighted_binary_crossentropy`
- `weighted_categorical_crossentropy`
- `weighted_sparse_categorical_crossentropy`
- `symmetric_crossentropy`
- `generalized_crossentropy`
- `taylor_crossentropy`
- `normalized_crossentropy`
- `bi_tempered`
- `keypoint_l1`
- `keypoint_l2`
- `keypoint_distance_loss`
- `wing_loss`
- `oks_loss`
- `keypoint_huber`
- `keypoint_log_cosh`
- `keypoint_pseudo_huber`
- `keypoint_charbonnier`
- `keypoint_geman_mcclure`
- `gram_matrix`
- `content_loss`
- `style_loss`
- `style_transfer_loss`
- `color_loss`
- `adversarial_loss`
- `generator_loss`
- `discriminator_loss`
- `wasserstein_loss`
- `hinge_gan_loss`
- `least_squares_generator_loss`
- `least_squares_discriminator_loss`
- `relativistic_generator_loss`
- `relativistic_discriminator_loss`
- `boundary_equilibrium_loss`
- `feature_matching_loss`
- `dragan_loss`
- `wasserstein_generator_loss`
- `wasserstein_discriminator_loss`
- `non_saturating_generator_loss`
- `cycle_consistency_loss`
- `identity_loss`
- `perceptual_loss`
- `feature_consistency_loss`
- `cycle_gan_loss`
- `depth_l1`
- `depth_l2`
- `berhu`
- `silog`
- `scale_invariant_loss`

`mean_squared_error`, `mean_absolute_error`,
`mean_absolute_percentage_error`, and `mean_squared_logarithmic_error` provide
Keras-compatible regression losses with `options.reduction = "none" | "mean" |
"sum"` (default `"sum_over_batch_size"`). `binary_crossentropy` supports
probability inputs or `options.from_logits = true`; its capitalized aliases are
available.

`categorical_crossentropy` accepts probability rows or logits via
`options.from_logits = true`. `sparse_categorical_crossentropy` takes integer
labels and requires `options.num_classes` or a static class dimension.
`poisson` treats predictions as non-negative rates, `cosine_similarity`
normalizes along the last axis, and `categorical_hinge` expects labels in
`{-1, 1}`. Their capitalized aliases are available.

`squared_hinge` squares the hinge margin, `huber` exposes the smooth-L1 loss
with `options.delta`, and `log_loss` dispatches to binary or categorical
crossentropy. `categorical_focal_crossentropy` and
`sparse_categorical_focal_crossentropy` apply `options.alpha`/`options.gamma`
to class-balanced focal loss. `gaussian_nll`, `laplace_nll`, and `cauchy_nll`
score probabilistic regression; `tweedie` and `gamma` provide deviance losses.
`charbonnier`, `ssim`, `psnr`, `total_variation`, and `gradient_difference`
provide image reconstruction and regularization losses. `iou`, `alpha_iou`,
`diou`, `ciou`, and `eiou` add bounding-box regression variants. `jaccard`,
`focal_tversky`, `sensitivity`, `specificity`, and `balanced_crossentropy`
cover binary segmentation masks. `label_smoothed_crossentropy` and
`sparse_label_smoothed_crossentropy` add smoothed language-model losses.
`tukey_biweight`, `andrews_wave`, `fair`, `cauchy`, and `geman_mcclure` provide
robust M-estimator regression losses. `ctc` exposes the CTC loss. `distillation`, `soft_target_crossentropy`,
`feature_distillation`, `attention_transfer`, and `relational_distillation`
cover knowledge distillation. `categorical_dice`, `categorical_jaccard`,
`categorical_tversky`, `categorical_focal_tversky`, and
`categorical_sensitivity` add multiclass segmentation losses. `bpr`,
`hinge_rank`, `ranknet`, `listwise_softmax`, and `soft_ndcg` provide ranking
objectives. `balanced_softmax`, `class_balanced_focal`, and weighted
cross-entropy variants handle class imbalance. `symmetric_crossentropy`,
`generalized_crossentropy`, `taylor_crossentropy`, `normalized_crossentropy`,
and `bi_tempered` target noisy labels. `keypoint_l1`, `keypoint_l2`,
`keypoint_distance_loss`, `wing_loss`, and `oks_loss` cover pose regression;
`keypoint_huber`, `keypoint_log_cosh`, `keypoint_pseudo_huber`,
`keypoint_charbonnier`, and `keypoint_geman_mcclure` add robust variants.
`gram_matrix`, `content_loss`, `style_loss`, `style_transfer_loss`, and
`color_loss` cover neural style transfer. `adversarial_loss`, `generator_loss`,
`discriminator_loss`, `wasserstein_loss`, and `hinge_gan_loss` cover GAN
training; `least_squares_generator_loss`,
`least_squares_discriminator_loss`, `relativistic_generator_loss`,
`relativistic_discriminator_loss`, and `boundary_equilibrium_loss` add LSGAN,
RaLSGAN, and BEGAN objectives; `feature_matching_loss`, `dragan_loss`,
`wasserstein_generator_loss`, `wasserstein_discriminator_loss`, and
`non_saturating_generator_loss` add stabilization objectives; `cycle_consistency_loss`,
`identity_loss`, `perceptual_loss`, `feature_consistency_loss`, and `cycle_gan_loss`
cover CycleGAN training; `depth_l1`, `depth_l2`, `berhu`, `silog`, and
`scale_invariant_loss` cover depth regression. `abs_relative_error`,
`squared_relative_error`, `depth_rmse`, `depth_log_rmse`, and `depth_accuracy`
cover depth metrics; `endpoint_error`, `angular_error`,
`flow_magnitude_error`, `flow_outlier_rate`, and `flow_accuracy` cover optical
flow; `flow_l1`, `flow_l2`, `endpoint_loss`, `angular_loss`, and
`flow_magnitude_loss` cover flow regression. `chamfer_distance`,
`nearest_neighbor_distance`, `earth_mover_distance`, `pointcloud_l1`, and
`pointcloud_l2` cover point-cloud regression; `chamfer_distance`,
`nearest_neighbor_accuracy`, `pointcloud_rmse`, `pointcloud_mae`, and
`pointcloud_outlier_rate` cover point-cloud metrics. `translation_error`,
`rotation_error`, `pose_error`, `scale_error`, and `registration_accuracy`
cover point-cloud registration; `translation_loss`, `rotation_loss`,
`scale_loss`, `pose_loss`, and `registration_loss` provide registration
objectives. `normal_angular_error`, `normal_accuracy`, `normal_rmse`,
`normal_mae`, and `normal_outlier_rate` cover normal estimation;
`normal_cosine_loss`, `normal_l1`, `normal_l2`, `normal_angular_loss`, and
`normal_consistency_loss` provide normal objectives. `mesh_edge_length`,
`mesh_face_area`, `mesh_face_perimeter`, `mesh_triangle_aspect_ratio`, and
`mesh_surface_area` cover triangle-mesh geometry; `mesh_edge_length_loss`,
`mesh_face_area_loss`, `mesh_perimeter_loss`, `mesh_aspect_ratio_loss`, and
`mesh_surface_area_loss` provide mesh regularization objectives.
`box3d_center_loss`, `box3d_size_loss`, `box3d_heading_loss`,
`box3d_volume_loss`, and `box3d_distance_loss` cover 3D box regression;
`box3d_surface_area_loss`, `box3d_diagonal_loss`,
`box3d_aspect_ratio_loss`, `box3d_center_l1`, and `box3d_size_l1` extend 3D
objectives; `box3d_iou_loss`, `box3d_giou_loss`, `box3d_diou_loss`,
`box3d_heading_cosine_loss`, and `box3d_center_rmse_loss` add overlap-based 3D
losses.
`box3d_center_distance`, `box3d_size_rmse`, `box3d_heading_error`,
`box3d_volume_error`, and `box3d_iou` cover 3D box metrics;
`box3d_surface_area_error`, `box3d_diagonal_error`,
`box3d_aspect_ratio_error`, `box3d_center_rmse`, and `box3d_size_mae` extend
3D diagnostics; `box3d_center_accuracy`, `box3d_size_accuracy`,
`box3d_heading_accuracy`, `box3d_volume_accuracy`, and
`box3d_diagonal_accuracy` add thresholded 3D accuracies; `box3d_iou_accuracy`,
`box3d_iou_outlier_rate`, `box3d_iou_mae`, `box3d_iou_rmse`, and
`box3d_iou_min` add IoU diagnostics; `box3d_iou_max`, `box3d_iou_variance`,
`box3d_iou_std`, `box3d_center_distance_max`, and `box3d_size_error_max` add
batch statistics; `box3d_giou`, `box3d_diou`, `box3d_giou_accuracy`,
`box3d_diou_accuracy`, and `box3d_diou_mae` add GIoU/DIoU diagnostics;
`box3d_giou_mae`, `box3d_giou_min`, `box3d_diou_min`, `box3d_giou_std`, and
`box3d_diou_std` extend GIoU/DIoU statistics. `rotation_matrix_rmse`,
`rotation_matrix_mae`, `rotation_orthogonality_error`,
`rotation_determinant_error`, and `rotation_determinant_accuracy` cover
rotation-matrix validity; `rotation_matrix_l1`, `rotation_matrix_l2`,
`rotation_orthogonality_loss`, `rotation_determinant_loss`, and
`rotation_geodesic_loss` provide rotation objectives. `quaternion_angular_error`,
`quaternion_distance`, `quaternion_norm_error`, `quaternion_accuracy`, and
`quaternion_dot` cover quaternion metrics; `quaternion_l1`, `quaternion_l2`,
`quaternion_cosine_loss`, `quaternion_angular_loss`, and `quaternion_norm_loss`
provide quaternion objectives. `signal_energy`, `root_mean_square`,
`crest_factor`, `rms_error`, and `signal_to_noise_ratio` cover signal
diagnostics; `peak_amplitude`, `average_magnitude`, `dynamic_range`,
`rms_to_peak_ratio`, and `zero_crossing_rate` extend them;
`signal_positive_ratio`, `signal_negative_ratio`, `signal_zero_ratio`,
`signal_gradient_energy`, and `signal_smoothness` add regularity metrics;
`signal_mean_absolute_difference`, `signal_variance`, `signal_covariance`,
`signal_correlation`, and `signal_cosine_similarity` add statistical
comparisons; `histogram_mean`, `histogram_std`, `histogram_entropy`,
`histogram_skewness`, and `histogram_kurtosis` cover weighted histogram
statistics; `histogram_l1_distance`, `histogram_l2_distance`,
`histogram_cross_entropy`, `histogram_kl_divergence`, and
`histogram_jensen_shannon_divergence` compare histograms;
`histogram_chi_square_distance`, `histogram_bhattacharyya_distance`,
`histogram_hellinger_distance`, `histogram_total_variation_distance`, and
`histogram_overlap` add distance and overlap metrics; `point_distance`,
`point_accuracy`, `point_mae`, `point_rmse`, and `point_outlier_rate` cover 2D
point metrics; `point_l1`, `point_l2`, `point_distance_loss`,
`point_rmse_loss`, and `point_margin_loss` provide 2D point objectives;
`embedding_cosine_similarity`, `embedding_cosine_distance`,
`embedding_l2_distance`, `embedding_centroid_distance`, and
`embedding_pairwise_cosine_mean` cover embedding diagnostics;
`embedding_pairwise_cosine_std`, `embedding_pairwise_cosine_max`,
`embedding_pairwise_cosine_min`, `embedding_centroid_norm`, and
`embedding_variance` extend embedding statistics;
`embedding_pairwise_cosine_variance`, `embedding_centroid_cosine_mean`,
`embedding_centroid_cosine_min`, `embedding_centroid_cosine_max`, and
`embedding_centroid_cosine_std` add centroid-similarity diagnostics;
`embedding_alignment`, `embedding_uniformity`,
`embedding_positive_similarity`, `embedding_negative_similarity`, and
`embedding_similarity_gap` cover contrastive diagnostics;
`embedding_retrieval_precision_at_k`, `embedding_retrieval_recall_at_k`,
`embedding_retrieval_mrr`, `embedding_retrieval_map`, and
`embedding_retrieval_accuracy` cover embedding retrieval;
`embedding_retrieval_hit_rate_at_k`, `embedding_retrieval_f1_at_k`,
`embedding_retrieval_mrr_at_k`, `embedding_retrieval_ndcg_at_k`, and
`embedding_retrieval_mean_rank` extend retrieval diagnostics;
`embedding_pairwise_distance_mean`, `embedding_pairwise_distance_variance`,
`embedding_pairwise_distance_std`, `embedding_pairwise_distance_max`, and
`embedding_pairwise_distance_min` cover pairwise distance statistics;
`embedding_pairwise_distance_mean_loss`,
`embedding_pairwise_distance_variance_loss`,
`embedding_pairwise_distance_std_loss`, `embedding_pairwise_distance_max_loss`,
and `embedding_pairwise_distance_min_loss` provide distance regularization.
`curve_length`, `curve_auc`, `curve_gradient_mean`, `curve_gradient_std`, and
`curve_monotonicity` cover curve geometry; `curve_slope_max`,
`curve_slope_min`, `curve_slope_variance`, `curve_curvature_mean`, and
`curve_curvature_max` extend slope/curvature diagnostics;
`curve_slope_range`, `curve_slope_absolute_mean`, `curve_slope_energy`,
`curve_slope_mad`, and `curve_slope_cv` extend slope diagnostics;
`curve_curvature_std`, `curve_chord_length`, `curve_straightness`,
`curve_vertical_range`, and `curve_absolute_slope_max` extend curve
properties; `curve_l1_loss`, `curve_l2_loss`, `curve_rmse_loss`,
`curve_max_error`, and `curve_area_error` provide curve-fitting objectives;
`curve_mape_loss`, `curve_smape_loss`, `curve_r2_loss`,
`curve_explained_variance_loss`, and `curve_msle_loss` add relative-error
objectives; `point_distance_mean_loss`, `point_distance_variance_loss`,
`point_distance_std_loss`, `point_distance_max_loss`, and
`point_distance_min_loss` add point-distance objectives;
`point_centroid_norm_loss`, `point_spread_loss`, `point_radius_max_loss`,
`point_bbox_diagonal_loss`, and `point_bbox_volume_loss` add point-cloud
geometry objectives; `point_nearest_neighbor_mean_loss`,
`point_nearest_neighbor_min_loss`, `point_nearest_neighbor_max_loss`,
`point_farthest_neighbor_mean_loss`, and
`point_farthest_neighbor_min_loss` add neighbor-distance objectives;
`curve_slope_l1_loss`, `curve_slope_l2_loss`, `curve_slope_rmse_loss`,
`curve_slope_cosine_loss`, and `curve_curvature_l1_loss` provide derivative
objectives; `curve_slope_huber_loss`, `curve_slope_pseudo_huber_loss`,
`curve_slope_log_cosh_loss`, `curve_slope_charbonnier_loss`, and
`curve_slope_pinball_loss` add robust slope objectives;
`curve_curvature_huber_loss`, `curve_curvature_pseudo_huber_loss`,
`curve_curvature_log_cosh_loss`, `curve_curvature_charbonnier_loss`, and
`curve_curvature_pinball_loss` add robust curvature objectives;
`curve_slope_mean_loss`, `curve_slope_max_loss`, `curve_slope_min_loss`,
`curve_slope_variance_loss`, and `curve_slope_std_loss` compare slope
statistics;
`curve_curvature_mean_loss`, `curve_curvature_max_loss`,
`curve_curvature_min_loss`, `curve_curvature_variance_loss`, and
`curve_curvature_std_loss` compare curvature statistics; `curve_huber_loss`, `curve_pseudo_huber_loss`,
`curve_log_cosh_loss`, `curve_charbonnier_loss`, and `curve_pinball_loss` add
robust curve objectives; `curve_l1_regularization_loss`,
`curve_l2_regularization_loss`, `curve_euclidean_regularization_loss`,
`curve_max_regularization_loss`, and `curve_range_regularization_loss` add
curve regularization; `curve_slope_l1_regularization_loss`,
`curve_slope_l2_regularization_loss`,
`curve_slope_euclidean_regularization_loss`,
`curve_slope_max_regularization_loss`, and
`curve_slope_range_regularization_loss` add slope regularization;
`curve_curvature_l1_regularization_loss`,
`curve_curvature_l2_regularization_loss`,
`curve_curvature_euclidean_regularization_loss`,
`curve_curvature_max_regularization_loss`, and
`curve_curvature_range_regularization_loss` add curvature regularization;
`curve_signed_area_regularization_loss`,
`curve_centroid_x_regularization_loss`,
`curve_centroid_y_regularization_loss`,
`curve_centroid_norm_regularization_loss`, and
`curve_bbox_area_regularization_loss` add polygon regularization;
`curve_signed_area_loss`, `curve_centroid_y_loss`,
`curve_centroid_norm_loss`, `curve_bbox_area_loss`, and
`curve_bbox_height_loss` compare curve geometry; `curve_bbox_width_loss`,
`curve_bbox_perimeter_loss`, `curve_bbox_diagonal_loss`,
`curve_bbox_aspect_ratio_loss`, and `curve_bbox_center_y_loss` extend
bounding-box comparisons; `curve_segment_length_mean_loss`,
`curve_segment_length_max_loss`, `curve_segment_length_min_loss`,
`curve_segment_length_variance_loss`, and `curve_segment_length_std_loss`
compare segment-length statistics;
`curve_segment_length_l1_regularization_loss`,
`curve_segment_length_l2_regularization_loss`,
`curve_segment_length_euclidean_regularization_loss`,
`curve_segment_length_max_regularization_loss`, and
`curve_segment_length_range_regularization_loss` add segment-length
regularization; `curve_segment_length_huber_loss`,
`curve_segment_length_pseudo_huber_loss`,
`curve_segment_length_log_cosh_loss`,
`curve_segment_length_charbonnier_loss`, and
`curve_segment_length_pinball_loss` add robust segment-length objectives; `curve_mae`, `curve_mse`, `curve_rmse`,
`curve_mape`, and `curve_smape` measure curve prediction error;
`curve_bias`, `curve_max_abs_error`, `curve_r2_score`,
`curve_explained_variance`, and `curve_msle` extend curve error diagnostics;
`curve_signed_area`, `curve_centroid_x`, `curve_centroid_y`,
`curve_centroid_norm`, and `curve_bbox_area` cover polygon geometry;
`curve_bbox_width`, `curve_bbox_height`, `curve_bbox_perimeter`,
`curve_bbox_diagonal`, and `curve_bbox_aspect_ratio` extend bounding-box
diagnostics; `curve_segment_length_mean`, `curve_segment_length_max`,
`curve_segment_length_min`, `curve_segment_length_variance`, and
`curve_segment_length_std` add segment-length statistics;
`curve_segment_length_range`, `curve_segment_length_ratio`,
`curve_segment_length_cv`, `curve_segment_length_energy`, and
`curve_segment_length_mad` extend segment-length diagnostics;
`curve_curvature_variance`, `curve_curvature_range`,
`curve_curvature_absolute_mean`, `curve_curvature_energy`, and
`curve_curvature_mad` extend curvature diagnostics;
`curve_turning_angle_mean`, `curve_turning_angle_max`,
`curve_turning_angle_sum`, `curve_turning_angle_variance`, and
`curve_turning_angle_std` cover turning-angle statistics;
`curve_turning_angle_mean_loss`, `curve_turning_angle_max_loss`,
`curve_turning_angle_sum_loss`, `curve_turning_angle_variance_loss`, and
`curve_turning_angle_std_loss` compare turning-angle statistics;
`curve_turning_angle_min_loss`, `curve_turning_angle_energy_loss`,
`curve_turning_angle_mad_loss`, `curve_turning_angle_cv_loss`, and
`curve_turning_angle_range_loss` extend turning-angle comparisons;
`curve_turning_angle_min`, `curve_turning_angle_energy`,
`curve_turning_angle_mad`, `curve_turning_angle_cv`, and
`curve_turning_angle_range` extend turning-angle diagnostics;
`curve_segment_angle_mean`, `curve_segment_angle_max`,
`curve_segment_angle_min`, `curve_segment_angle_variance`, and
`curve_segment_angle_std` cover segment orientations;
`curve_segment_angle_mean_loss`, `curve_segment_angle_max_loss`,
`curve_segment_angle_min_loss`, `curve_segment_angle_variance_loss`, and
`curve_segment_angle_std_loss` compare segment-orientation statistics;
`curve_segment_angle_range_loss`, `curve_segment_angle_energy_loss`,
`curve_segment_angle_mad_loss`, `curve_segment_angle_cv_loss`, and
`curve_segment_angle_absolute_mean_loss` extend segment-orientation
comparisons; `curve_segment_angle_l1_regularization_loss`,
`curve_segment_angle_l2_regularization_loss`,
`curve_segment_angle_euclidean_regularization_loss`,
`curve_segment_angle_max_regularization_loss`, and
`curve_segment_angle_range_regularization_loss` add orientation
regularization; `curve_speed_mean_loss`, `curve_speed_max_loss`,
`curve_speed_min_loss`, `curve_speed_variance_loss`, and
`curve_speed_std_loss` compare segment speeds; `curve_speed_range_loss`,
`curve_speed_energy_loss`, `curve_speed_mad_loss`, `curve_speed_cv_loss`,
and `curve_speed_ratio_loss` extend speed comparisons;
`curve_speed_l1_regularization_loss`,
`curve_speed_l2_regularization_loss`,
`curve_speed_euclidean_regularization_loss`,
`curve_speed_max_regularization_loss`, and
`curve_speed_range_regularization_loss` add speed regularization;
`curve_segment_angle_range`, `curve_segment_angle_energy`,
`curve_segment_angle_mad`, `curve_segment_angle_cv`, and
`curve_segment_angle_absolute_mean` extend segment-orientation diagnostics;
`curve_speed_mean`, `curve_speed_max`, `curve_speed_min`,
`curve_speed_variance`, and `curve_speed_std` measure segment speeds;
`curve_speed_range`, `curve_speed_energy`, `curve_speed_mad`,
`curve_speed_cv`, and `curve_speed_ratio` extend speed diagnostics;
`curve_acceleration_mean`, `curve_acceleration_max`,
`curve_acceleration_min`, `curve_acceleration_variance`, and
`curve_acceleration_std` measure speed changes;
`curve_acceleration_range`, `curve_acceleration_energy`,
`curve_acceleration_mad`, `curve_acceleration_cv`, and
`curve_acceleration_absolute_mean` extend acceleration diagnostics;
`curve_jerk_mean`, `curve_jerk_max`, `curve_jerk_min`,
`curve_jerk_variance`, and `curve_jerk_std` measure acceleration changes;
`curve_jerk_mean_loss`, `curve_jerk_max_loss`, `curve_jerk_min_loss`,
`curve_jerk_variance_loss`, and `curve_jerk_std_loss` compare jerk
statistics; `curve_jerk_range`, `curve_jerk_energy`, `curve_jerk_mad`,
`curve_jerk_cv`, and `curve_jerk_absolute_mean` extend jerk diagnostics;
`curve_snap_mean`, `curve_snap_max`, `curve_snap_min`,
`curve_snap_variance`, and `curve_snap_std` measure jerk changes;
`curve_crackle_mean`, `curve_crackle_max`, `curve_crackle_min`,
`curve_crackle_variance`, and `curve_crackle_std` measure snap changes;
`curve_pop_mean`, `curve_pop_max`, `curve_pop_min`,
`curve_pop_variance`, and `curve_pop_std` measure crackle changes;
`curve_drop_mean`, `curve_drop_max`, `curve_drop_min`,
`curve_drop_variance`, and `curve_drop_std` measure pop changes;
`curve_lock_mean`, `curve_lock_max`, `curve_lock_min`,
`curve_lock_variance`, and `curve_lock_std` measure drop changes;
`curve_lock_mean_loss`, `curve_lock_max_loss`, `curve_lock_min_loss`,
`curve_lock_variance_loss`, and `curve_lock_std_loss` compare lock
statistics; `curve_lock_range`, `curve_lock_energy`, `curve_lock_mad`,
`curve_lock_cv`, and `curve_lock_absolute_mean` extend lock diagnostics;
`curve_absolute_area`, `curve_bbox_fill_ratio`, `curve_chord_diagonal_ratio`,
`curve_length_perimeter_ratio`, and `curve_length_diagonal_ratio` add
curve geometry ratios; `curve_absolute_area_loss`,
`curve_bbox_fill_ratio_loss`, `curve_chord_diagonal_ratio_loss`,
`curve_length_perimeter_ratio_loss`, and
`curve_length_diagonal_ratio_loss` compare curve geometry ratios;
`curve_absolute_area_regularization_loss`,
`curve_bbox_fill_ratio_regularization_loss`,
`curve_chord_diagonal_ratio_regularization_loss`,
`curve_length_perimeter_ratio_regularization_loss`, and
`curve_length_diagonal_ratio_regularization_loss` regularize curve geometry
ratios; `curve_bbox_center_x`, `curve_bbox_center_y`,
`curve_bbox_center_norm`, `curve_centroid_bbox_center_distance`, and
`curve_bbox_eccentricity` add bounding-box geometry metrics;
`curve_bbox_center_x_loss`, `curve_bbox_center_norm_loss`,
`curve_centroid_bbox_center_distance_loss`, and
`curve_bbox_eccentricity_loss` compare center/eccentricity geometry, and
`curve_bbox_center_x_regularization_loss` regularizes the horizontal center;
`curve_bbox_center_y_regularization_loss`,
`curve_bbox_center_norm_regularization_loss`,
`curve_centroid_bbox_center_distance_regularization_loss`,
`curve_bbox_eccentricity_regularization_loss`, and
`curve_bbox_aspect_ratio_regularization_loss` regularize bounding-box
geometry; `curve_slope_skewness`, `curve_slope_kurtosis`,
`curve_speed_skewness`, `curve_speed_kurtosis`, and
`curve_curvature_skewness` add distribution-shape diagnostics;
`curve_curvature_kurtosis`, `curve_segment_length_skewness`,
`curve_segment_length_kurtosis`, `curve_turning_angle_skewness`, and
`curve_turning_angle_kurtosis` extend distribution-shape diagnostics;
`curve_slope_skewness_loss`, `curve_slope_kurtosis_loss`,
`curve_speed_skewness_loss`, `curve_speed_kurtosis_loss`, and
`curve_curvature_skewness_loss` compare distribution-shape statistics;
`curve_curvature_kurtosis_loss`, `curve_segment_length_skewness_loss`,
`curve_segment_length_kurtosis_loss`, `curve_turning_angle_skewness_loss`,
and `curve_turning_angle_kurtosis_loss` extend shape comparisons;
`curve_lock_range_loss`, `curve_lock_energy_loss`, `curve_lock_mad_loss`,
`curve_lock_cv_loss`, and `curve_lock_absolute_mean_loss` extend lock
comparisons; `curve_lock_l1_regularization_loss`,
`curve_lock_l2_regularization_loss`,
`curve_lock_euclidean_regularization_loss`,
`curve_lock_max_regularization_loss`, and
`curve_lock_range_regularization_loss` add lock regularization;
`curve_drop_mean_loss`, `curve_drop_max_loss`, `curve_drop_min_loss`,
`curve_drop_variance_loss`, and `curve_drop_std_loss` compare drop
statistics; `curve_drop_range`, `curve_drop_energy`, `curve_drop_mad`,
`curve_drop_cv`, and `curve_drop_absolute_mean` extend drop diagnostics;
`curve_drop_range_loss`, `curve_drop_energy_loss`, `curve_drop_mad_loss`,
`curve_drop_cv_loss`, and `curve_drop_absolute_mean_loss` extend drop
comparisons; `curve_drop_l1_regularization_loss`,
`curve_drop_l2_regularization_loss`,
`curve_drop_euclidean_regularization_loss`,
`curve_drop_max_regularization_loss`, and
`curve_drop_range_regularization_loss` add drop regularization;
`curve_pop_mean_loss`, `curve_pop_max_loss`, `curve_pop_min_loss`,
`curve_pop_variance_loss`, and `curve_pop_std_loss` compare pop
statistics; `curve_pop_range`, `curve_pop_energy`, `curve_pop_mad`,
`curve_pop_cv`, and `curve_pop_absolute_mean` extend pop diagnostics;
`curve_pop_range_loss`, `curve_pop_energy_loss`, `curve_pop_mad_loss`,
`curve_pop_cv_loss`, and `curve_pop_absolute_mean_loss` extend pop
comparisons; `curve_pop_l1_regularization_loss`,
`curve_pop_l2_regularization_loss`,
`curve_pop_euclidean_regularization_loss`,
`curve_pop_max_regularization_loss`, and
`curve_pop_range_regularization_loss` add pop regularization;
`curve_crackle_mean_loss`, `curve_crackle_max_loss`,
`curve_crackle_min_loss`, `curve_crackle_variance_loss`, and
`curve_crackle_std_loss` compare crackle statistics;
`curve_crackle_range`, `curve_crackle_energy`, `curve_crackle_mad`,
`curve_crackle_cv`, and `curve_crackle_absolute_mean` extend crackle
diagnostics; `curve_crackle_range_loss`, `curve_crackle_energy_loss`,
`curve_crackle_mad_loss`, `curve_crackle_cv_loss`, and
`curve_crackle_absolute_mean_loss` extend crackle comparisons;
`curve_crackle_l1_regularization_loss`,
`curve_crackle_l2_regularization_loss`,
`curve_crackle_euclidean_regularization_loss`,
`curve_crackle_max_regularization_loss`, and
`curve_crackle_range_regularization_loss` add crackle regularization;
`curve_snap_mean_loss`, `curve_snap_max_loss`, `curve_snap_min_loss`,
`curve_snap_variance_loss`, and `curve_snap_std_loss` compare snap
statistics; `curve_snap_range`, `curve_snap_energy`, `curve_snap_mad`,
`curve_snap_cv`, and `curve_snap_absolute_mean` extend snap diagnostics;
`curve_snap_range_loss`, `curve_snap_energy_loss`, `curve_snap_mad_loss`,
`curve_snap_cv_loss`, and `curve_snap_absolute_mean_loss` extend snap
comparisons; `curve_snap_l1_regularization_loss`,
`curve_snap_l2_regularization_loss`,
`curve_snap_euclidean_regularization_loss`,
`curve_snap_max_regularization_loss`, and
`curve_snap_range_regularization_loss` add snap regularization;
`curve_jerk_range_loss`, `curve_jerk_energy_loss`, `curve_jerk_mad_loss`,
`curve_jerk_cv_loss`, and `curve_jerk_absolute_mean_loss` extend jerk
comparisons; `curve_jerk_l1_regularization_loss`,
`curve_jerk_l2_regularization_loss`,
`curve_jerk_euclidean_regularization_loss`,
`curve_jerk_max_regularization_loss`, and
`curve_jerk_range_regularization_loss` add jerk regularization;
`curve_acceleration_mean_loss`, `curve_acceleration_max_loss`,
`curve_acceleration_min_loss`, `curve_acceleration_variance_loss`, and
`curve_acceleration_std_loss` compare acceleration statistics;
`curve_acceleration_range_loss`, `curve_acceleration_energy_loss`,
`curve_acceleration_mad_loss`, `curve_acceleration_cv_loss`, and
`curve_acceleration_absolute_mean_loss` extend acceleration comparisons;
`curve_acceleration_l1_regularization_loss`,
`curve_acceleration_l2_regularization_loss`,
`curve_acceleration_euclidean_regularization_loss`,
`curve_acceleration_max_regularization_loss`, and
`curve_acceleration_range_regularization_loss` add acceleration
regularization; `vector_l1_norm`, `vector_l2_norm`, `vector_linf_norm`,
`vector_cosine_similarity`, and `vector_cosine_distance` cover vector
geometry; `vector_l1_loss`, `vector_l2_loss`, `vector_rmse_loss`,
`vector_max_error`, and `vector_cosine_loss` provide vector objectives;
`vector_mape_loss`, `vector_smape_loss`, `vector_r2_loss`,
`vector_explained_variance_loss`, and `vector_msle_loss` add relative-error
objectives;
`vector_l1_regularization_loss`, `vector_l2_regularization_loss`,
`vector_euclidean_regularization_loss`, `vector_max_regularization_loss`, and
`vector_range_regularization_loss` add vector regularization;
`vector_huber_loss`, `vector_pseudo_huber_loss`, `vector_log_cosh_loss`,
`vector_charbonnier_loss`, and `vector_pinball_loss` add robust vector
objectives;
`matrix_l1_loss`, `matrix_l2_loss`, `matrix_frobenius_loss`,
`matrix_max_error`, and `matrix_cosine_loss` add matrix objectives;
`matrix_mape_loss`, `matrix_smape_loss`, `matrix_r2_loss`,
`matrix_explained_variance_loss`, and `matrix_msle_loss` add relative-error
objectives;
`matrix_huber_loss`, `matrix_pseudo_huber_loss`, `matrix_log_cosh_loss`,
`matrix_charbonnier_loss`, and `matrix_pinball_loss` add robust matrix
objectives;
`matrix_symmetry_loss`, `matrix_diagonal_loss`,
`matrix_off_diagonal_loss`, `matrix_l1_regularization_loss`, and
`matrix_frobenius_regularization_loss` add structural objectives;
`matrix_l2_regularization_loss`, `matrix_max_regularization_loss`,
`matrix_range_regularization_loss`, `matrix_diagonal_regularization_loss`,
and `matrix_off_diagonal_regularization_loss` add matrix regularization;
`tensor_l1_loss`, `tensor_l2_loss`, `tensor_rmse_loss`, `tensor_max_error`,
and `tensor_cosine_loss` add tensor-wide objectives; `tensor_mape_loss`,
`tensor_smape_loss`, `tensor_r2_loss`, `tensor_explained_variance_loss`, and
`tensor_msle_loss` add relative-error objectives;
`tensor_l1_regularization_loss`, `tensor_l2_regularization_loss`,
`tensor_frobenius_regularization_loss`, `tensor_max_regularization_loss`, and
`tensor_range_regularization_loss` add tensor regularization;
`tensor_huber_loss`, `tensor_pseudo_huber_loss`, `tensor_log_cosh_loss`,
`tensor_charbonnier_loss`, and `tensor_pinball_loss` add robust tensor
objectives;
`vector_angle`, `vector_l1_distance`, `vector_l2_distance`,
`vector_linf_distance`, and `vector_relative_error` add vector diagnostics;
`vector_positive_count`, `vector_negative_count`, `vector_zero_count`,
`vector_nonzero_count`, and `vector_absolute_max` add vector count
diagnostics; `vector_sum`, `vector_range`, `vector_absolute_mean`,
`vector_positive_ratio`, and `vector_negative_ratio` add vector summaries;
`vector_mae`, `vector_mse`, `vector_rmse`, `vector_mape`, and `vector_smape`
measure vector prediction error; `vector_bias`, `vector_max_abs_error`,
`vector_r2_score`, `vector_explained_variance`, and `vector_msle` extend
vector error diagnostics;
`matrix_frobenius_norm`, `matrix_entrywise_mean`, `matrix_entrywise_std`,
`matrix_max_abs`, and `matrix_trace` add matrix diagnostics;
`matrix_l1_distance`, `matrix_l2_distance`, `matrix_frobenius_distance`,
`matrix_relative_error`, and `matrix_cosine_similarity` compare matrices;
`matrix_mae`, `matrix_mse`, `matrix_rmse`, `matrix_mape`, and `matrix_smape`
measure matrix prediction error; `matrix_bias`, `matrix_max_abs_error`,
`matrix_r2_score`, `matrix_explained_variance`, and `matrix_msle` extend
matrix error diagnostics;
`matrix_diagonal_mean`, `matrix_off_diagonal_mean`, `matrix_symmetry_error`,
`matrix_positive_ratio`, and `matrix_negative_ratio` add structure metrics;
`matrix_positive_count`, `matrix_negative_count`, `matrix_zero_count`,
`matrix_nonzero_count`, and `matrix_entrywise_sum` add count/sum
diagnostics; `matrix_zero_ratio`, `matrix_nonzero_ratio`, `matrix_midrange`,
`matrix_absolute_min`, and `matrix_range` add summary diagnostics;
`matrix_diagonal_std`, `matrix_diagonal_max`, `matrix_diagonal_min`,
`matrix_off_diagonal_std`, and `matrix_absolute_mean` add diagonal and
magnitude diagnostics; `matrix_diagonal_variance`, `matrix_diagonal_range`,
`matrix_off_diagonal_max`, `matrix_off_diagonal_min`, and
`matrix_off_diagonal_range` add spread diagnostics; `tensor_mean`,
`tensor_variance`, `tensor_std`, `tensor_l1_norm`, and `tensor_l2_norm` add
tensor-wide statistics; `tensor_l1_distance`, `tensor_l2_distance`,
`tensor_frobenius_distance`, `tensor_relative_error`, and
`tensor_cosine_similarity` compare tensors; `tensor_mae`, `tensor_mse`,
`tensor_rmse`, `tensor_mape`, and `tensor_smape` measure tensor prediction
error; `tensor_bias`, `tensor_max_abs_error`, `tensor_r2_score`,
`tensor_explained_variance`, and `tensor_msle` extend tensor error
diagnostics; `point_distance_mean`, `point_distance_variance`,
`point_distance_std`, `point_distance_max`, and `point_distance_min` cover
point-cloud distance statistics; `point_centroid_norm`, `point_spread`,
`point_radius_max`, `point_bbox_diagonal`, and `point_bbox_volume` add
point-cloud geometry; `point_nearest_neighbor_mean`,
`point_nearest_neighbor_min`, `point_nearest_neighbor_max`,
`point_farthest_neighbor_mean`, and `point_farthest_neighbor_min` add
neighbor-distance diagnostics; `tensor_max`, `tensor_min`,
`tensor_range`, `tensor_absolute_mean`, and `tensor_positive_ratio` summarize
tensor entries; `tensor_positive_count`, `tensor_negative_count`,
`tensor_zero_count`, `tensor_nonzero_count`, and `tensor_absolute_max`
extend tensor counting diagnostics; `tensor_negative_ratio`,
`tensor_zero_ratio`, `tensor_nonzero_ratio`, `tensor_absolute_min`, and
`tensor_midrange` add tensor summary diagnostics;
`embedding_pairwise_cosine_std_loss`, `embedding_pairwise_cosine_max_loss`,
`embedding_centroid_norm_loss`, `embedding_centroid_distance_loss`, and
`embedding_variance_loss` add embedding regularization;
`embedding_pairwise_cosine_variance_loss`,
`embedding_centroid_cosine_mean_loss`, `embedding_centroid_cosine_min_loss`,
`embedding_centroid_cosine_max_loss`, and
`embedding_centroid_cosine_std_loss` add centroid-similarity objectives;
`embedding_alignment_loss`, `embedding_uniformity_loss`,
`embedding_positive_similarity_loss`, `embedding_negative_similarity_loss`,
and `embedding_similarity_gap_loss` provide contrastive objectives;
`embedding_retrieval_infonce_loss`, `embedding_retrieval_margin_loss`,
`embedding_retrieval_triplet_loss`, `embedding_retrieval_binary_loss`, and
`embedding_retrieval_separation_loss` add retrieval objectives;
`embedding_cosine_loss`, `embedding_l2_loss`, `embedding_centroid_loss`,
`embedding_pairwise_cosine_loss`, and `embedding_cosine_margin_loss` provide
embedding objectives; `signal_l1`, `signal_l2`, `signal_rmse`, `signal_cosine_loss`,
and `signal_snr_loss` provide signal objectives; `signal_gradient_loss`,
`signal_smoothness_loss`, `signal_energy_loss`, `signal_peak_loss`, and
`signal_dynamic_range_loss` add regularization terms; `histogram_l1_loss`,
`histogram_l2_loss`, `histogram_cross_entropy_loss`, `histogram_kl_loss`, and
`histogram_jensen_shannon_loss` compare histograms;
`histogram_chi_square_loss`, `histogram_bhattacharyya_loss`,
`histogram_hellinger_loss`, `histogram_total_variation_loss`, and
`histogram_overlap_loss` add distance-based losses. `nt_xent`, `barlow_twins`, and the `vicreg_*` losses provide
self-supervised representation objectives. `balanced_softmax`, `class_balanced_focal`, and weighted
cross-entropy variants handle class imbalance. `symmetric_crossentropy`,
`generalized_crossentropy`, `taylor_crossentropy`, `normalized_crossentropy`,
and `bi_tempered` target noisy labels. `keypoint_l1`, `keypoint_l2`,
`keypoint_distance_loss`, `wing_loss`, and `oks_loss` cover pose regression;
`keypoint_huber`, `keypoint_log_cosh`, `keypoint_pseudo_huber`,
`keypoint_charbonnier`, and `keypoint_geman_mcclure` add robust variants.
`gram_matrix`, `content_loss`, `style_loss`, `style_transfer_loss`, and
`color_loss` cover neural style transfer. `adversarial_loss`, `generator_loss`,
`discriminator_loss`, `wasserstein_loss`, and `hinge_gan_loss` cover GAN
training; `least_squares_generator_loss`,
`least_squares_discriminator_loss`, `relativistic_generator_loss`,
`relativistic_discriminator_loss`, and `boundary_equilibrium_loss` add LSGAN,
RaLSGAN, and BEGAN objectives; `feature_matching_loss`, `dragan_loss`,
`wasserstein_generator_loss`, `wasserstein_discriminator_loss`, and
`non_saturating_generator_loss` add stabilization objectives; `cycle_consistency_loss`,
`identity_loss`, `perceptual_loss`, `feature_consistency_loss`, and `cycle_gan_loss`
cover CycleGAN training; `depth_l1`, `depth_l2`, `berhu`, `silog`, and
`scale_invariant_loss` cover depth regression. `abs_relative_error`,
`squared_relative_error`, `depth_rmse`, `depth_log_rmse`, and `depth_accuracy`
cover depth metrics; `endpoint_error`, `angular_error`,
`flow_magnitude_error`, `flow_outlier_rate`, and `flow_accuracy` cover optical
flow; `flow_l1`, `flow_l2`, `endpoint_loss`, `angular_loss`, and
`flow_magnitude_loss` cover flow regression. `chamfer_distance`,
`nearest_neighbor_distance`, `earth_mover_distance`, `pointcloud_l1`, and
`pointcloud_l2` cover point-cloud regression; `chamfer_distance`,
`nearest_neighbor_accuracy`, `pointcloud_rmse`, `pointcloud_mae`, and
`pointcloud_outlier_rate` cover point-cloud metrics. `translation_error`,
`rotation_error`, `pose_error`, `scale_error`, and `registration_accuracy`
cover point-cloud registration; `translation_loss`, `rotation_loss`,
`scale_loss`, `pose_loss`, and `registration_loss` provide registration
objectives. `normal_angular_error`, `normal_accuracy`, `normal_rmse`,
`normal_mae`, and `normal_outlier_rate` cover normal estimation;
`normal_cosine_loss`, `normal_l1`, `normal_l2`, `normal_angular_loss`, and
`normal_consistency_loss` provide normal objectives. `mesh_edge_length`,
`mesh_face_area`, `mesh_face_perimeter`, `mesh_triangle_aspect_ratio`, and
`mesh_surface_area` cover triangle-mesh geometry; `mesh_edge_length_loss`,
`mesh_face_area_loss`, `mesh_perimeter_loss`, `mesh_aspect_ratio_loss`, and
`mesh_surface_area_loss` provide mesh regularization objectives.
`box3d_center_loss`, `box3d_size_loss`, `box3d_heading_loss`,
`box3d_volume_loss`, and `box3d_distance_loss` cover 3D box regression;
`box3d_surface_area_loss`, `box3d_diagonal_loss`,
`box3d_aspect_ratio_loss`, `box3d_center_l1`, and `box3d_size_l1` extend 3D
objectives; `box3d_iou_loss`, `box3d_giou_loss`, `box3d_diou_loss`,
`box3d_heading_cosine_loss`, and `box3d_center_rmse_loss` add overlap-based 3D
losses.
`box3d_center_distance`, `box3d_size_rmse`, `box3d_heading_error`,
`box3d_volume_error`, and `box3d_iou` cover 3D box metrics;
`box3d_surface_area_error`, `box3d_diagonal_error`,
`box3d_aspect_ratio_error`, `box3d_center_rmse`, and `box3d_size_mae` extend
3D diagnostics; `box3d_center_accuracy`, `box3d_size_accuracy`,
`box3d_heading_accuracy`, `box3d_volume_accuracy`, and
`box3d_diagonal_accuracy` add thresholded 3D accuracies; `box3d_iou_accuracy`,
`box3d_iou_outlier_rate`, `box3d_iou_mae`, `box3d_iou_rmse`, and
`box3d_iou_min` add IoU diagnostics; `box3d_iou_max`, `box3d_iou_variance`,
`box3d_iou_std`, `box3d_center_distance_max`, and `box3d_size_error_max` add
batch statistics; `box3d_giou`, `box3d_diou`, `box3d_giou_accuracy`,
`box3d_diou_accuracy`, and `box3d_diou_mae` add GIoU/DIoU diagnostics;
`box3d_giou_mae`, `box3d_giou_min`, `box3d_diou_min`, `box3d_giou_std`, and
`box3d_diou_std` extend GIoU/DIoU statistics. `rotation_matrix_rmse`,
`rotation_matrix_mae`, `rotation_orthogonality_error`,
`rotation_determinant_error`, and `rotation_determinant_accuracy` cover
rotation-matrix validity; `rotation_matrix_l1`, `rotation_matrix_l2`,
`rotation_orthogonality_loss`, `rotation_determinant_loss`, and
`rotation_geodesic_loss` provide rotation objectives. `quaternion_angular_error`,
`quaternion_distance`, `quaternion_norm_error`, `quaternion_accuracy`, and
`quaternion_dot` cover quaternion metrics; `quaternion_l1`, `quaternion_l2`,
`quaternion_cosine_loss`, `quaternion_angular_loss`, and `quaternion_norm_loss`
provide quaternion objectives. `signal_energy`, `root_mean_square`,
`crest_factor`, `rms_error`, and `signal_to_noise_ratio` cover signal
diagnostics; `peak_amplitude`, `average_magnitude`, `dynamic_range`,
`rms_to_peak_ratio`, and `zero_crossing_rate` extend them;
`signal_positive_ratio`, `signal_negative_ratio`, `signal_zero_ratio`,
`signal_gradient_energy`, and `signal_smoothness` add regularity metrics;
`signal_mean_absolute_difference`, `signal_variance`, `signal_covariance`,
`signal_correlation`, and `signal_cosine_similarity` add statistical
comparisons; `histogram_mean`, `histogram_std`, `histogram_entropy`,
`histogram_skewness`, and `histogram_kurtosis` cover weighted histogram
statistics; `histogram_l1_distance`, `histogram_l2_distance`,
`histogram_cross_entropy`, `histogram_kl_divergence`, and
`histogram_jensen_shannon_divergence` compare histograms;
`histogram_chi_square_distance`, `histogram_bhattacharyya_distance`,
`histogram_hellinger_distance`, `histogram_total_variation_distance`, and
`histogram_overlap` add distance and overlap metrics; `point_distance`,
`point_accuracy`, `point_mae`, `point_rmse`, and `point_outlier_rate` cover 2D
point metrics; `point_l1`, `point_l2`, `point_distance_loss`,
`point_rmse_loss`, and `point_margin_loss` provide 2D point objectives;
`embedding_cosine_similarity`, `embedding_cosine_distance`,
`embedding_l2_distance`, `embedding_centroid_distance`, and
`embedding_pairwise_cosine_mean` cover embedding diagnostics;
`embedding_pairwise_cosine_std`, `embedding_pairwise_cosine_max`,
`embedding_pairwise_cosine_min`, `embedding_centroid_norm`, and
`embedding_variance` extend embedding statistics;
`embedding_pairwise_cosine_variance`, `embedding_centroid_cosine_mean`,
`embedding_centroid_cosine_min`, `embedding_centroid_cosine_max`, and
`embedding_centroid_cosine_std` add centroid-similarity diagnostics;
`embedding_alignment`, `embedding_uniformity`,
`embedding_positive_similarity`, `embedding_negative_similarity`, and
`embedding_similarity_gap` cover contrastive diagnostics;
`embedding_retrieval_precision_at_k`, `embedding_retrieval_recall_at_k`,
`embedding_retrieval_mrr`, `embedding_retrieval_map`, and
`embedding_retrieval_accuracy` cover embedding retrieval;
`embedding_retrieval_hit_rate_at_k`, `embedding_retrieval_f1_at_k`,
`embedding_retrieval_mrr_at_k`, `embedding_retrieval_ndcg_at_k`, and
`embedding_retrieval_mean_rank` extend retrieval diagnostics;
`embedding_pairwise_distance_mean`, `embedding_pairwise_distance_variance`,
`embedding_pairwise_distance_std`, `embedding_pairwise_distance_max`, and
`embedding_pairwise_distance_min` cover pairwise distance statistics;
`embedding_pairwise_distance_mean_loss`,
`embedding_pairwise_distance_variance_loss`,
`embedding_pairwise_distance_std_loss`, `embedding_pairwise_distance_max_loss`,
and `embedding_pairwise_distance_min_loss` provide distance regularization.
`curve_length`, `curve_auc`, `curve_gradient_mean`, `curve_gradient_std`, and
`curve_monotonicity` cover curve geometry; `curve_slope_max`,
`curve_slope_min`, `curve_slope_variance`, `curve_curvature_mean`, and
`curve_curvature_max` extend slope/curvature diagnostics;
`curve_slope_range`, `curve_slope_absolute_mean`, `curve_slope_energy`,
`curve_slope_mad`, and `curve_slope_cv` extend slope diagnostics;
`curve_curvature_std`, `curve_chord_length`, `curve_straightness`,
`curve_vertical_range`, and `curve_absolute_slope_max` extend curve
properties; `curve_l1_loss`, `curve_l2_loss`, `curve_rmse_loss`,
`curve_max_error`, and `curve_area_error` provide curve-fitting objectives;
`curve_mape_loss`, `curve_smape_loss`, `curve_r2_loss`,
`curve_explained_variance_loss`, and `curve_msle_loss` add relative-error
objectives; `point_distance_mean_loss`, `point_distance_variance_loss`,
`point_distance_std_loss`, `point_distance_max_loss`, and
`point_distance_min_loss` add point-distance objectives;
`point_centroid_norm_loss`, `point_spread_loss`, `point_radius_max_loss`,
`point_bbox_diagonal_loss`, and `point_bbox_volume_loss` add point-cloud
geometry objectives; `point_nearest_neighbor_mean_loss`,
`point_nearest_neighbor_min_loss`, `point_nearest_neighbor_max_loss`,
`point_farthest_neighbor_mean_loss`, and
`point_farthest_neighbor_min_loss` add neighbor-distance objectives;
`curve_slope_l1_loss`, `curve_slope_l2_loss`, `curve_slope_rmse_loss`,
`curve_slope_cosine_loss`, and `curve_curvature_l1_loss` provide derivative
objectives; `curve_slope_huber_loss`, `curve_slope_pseudo_huber_loss`,
`curve_slope_log_cosh_loss`, `curve_slope_charbonnier_loss`, and
`curve_slope_pinball_loss` add robust slope objectives;
`curve_curvature_huber_loss`, `curve_curvature_pseudo_huber_loss`,
`curve_curvature_log_cosh_loss`, `curve_curvature_charbonnier_loss`, and
`curve_curvature_pinball_loss` add robust curvature objectives;
`curve_slope_mean_loss`, `curve_slope_max_loss`, `curve_slope_min_loss`,
`curve_slope_variance_loss`, and `curve_slope_std_loss` compare slope
statistics;
`curve_curvature_mean_loss`, `curve_curvature_max_loss`,
`curve_curvature_min_loss`, `curve_curvature_variance_loss`, and
`curve_curvature_std_loss` compare curvature statistics; `curve_huber_loss`, `curve_pseudo_huber_loss`,
`curve_log_cosh_loss`, `curve_charbonnier_loss`, and `curve_pinball_loss` add
robust curve objectives; `curve_l1_regularization_loss`,
`curve_l2_regularization_loss`, `curve_euclidean_regularization_loss`,
`curve_max_regularization_loss`, and `curve_range_regularization_loss` add
curve regularization; `curve_slope_l1_regularization_loss`,
`curve_slope_l2_regularization_loss`,
`curve_slope_euclidean_regularization_loss`,
`curve_slope_max_regularization_loss`, and
`curve_slope_range_regularization_loss` add slope regularization;
`curve_curvature_l1_regularization_loss`,
`curve_curvature_l2_regularization_loss`,
`curve_curvature_euclidean_regularization_loss`,
`curve_curvature_max_regularization_loss`, and
`curve_curvature_range_regularization_loss` add curvature regularization;
`curve_signed_area_regularization_loss`,
`curve_centroid_x_regularization_loss`,
`curve_centroid_y_regularization_loss`,
`curve_centroid_norm_regularization_loss`, and
`curve_bbox_area_regularization_loss` add polygon regularization;
`curve_signed_area_loss`, `curve_centroid_y_loss`,
`curve_centroid_norm_loss`, `curve_bbox_area_loss`, and
`curve_bbox_height_loss` compare curve geometry; `curve_bbox_width_loss`,
`curve_bbox_perimeter_loss`, `curve_bbox_diagonal_loss`,
`curve_bbox_aspect_ratio_loss`, and `curve_bbox_center_y_loss` extend
bounding-box comparisons; `curve_segment_length_mean_loss`,
`curve_segment_length_max_loss`, `curve_segment_length_min_loss`,
`curve_segment_length_variance_loss`, and `curve_segment_length_std_loss`
compare segment-length statistics;
`curve_segment_length_l1_regularization_loss`,
`curve_segment_length_l2_regularization_loss`,
`curve_segment_length_euclidean_regularization_loss`,
`curve_segment_length_max_regularization_loss`, and
`curve_segment_length_range_regularization_loss` add segment-length
regularization; `curve_segment_length_huber_loss`,
`curve_segment_length_pseudo_huber_loss`,
`curve_segment_length_log_cosh_loss`,
`curve_segment_length_charbonnier_loss`, and
`curve_segment_length_pinball_loss` add robust segment-length objectives; `curve_mae`, `curve_mse`, `curve_rmse`,
`curve_mape`, and `curve_smape` measure curve prediction error;
`curve_bias`, `curve_max_abs_error`, `curve_r2_score`,
`curve_explained_variance`, and `curve_msle` extend curve error diagnostics;
`curve_signed_area`, `curve_centroid_x`, `curve_centroid_y`,
`curve_centroid_norm`, and `curve_bbox_area` cover polygon geometry;
`curve_bbox_width`, `curve_bbox_height`, `curve_bbox_perimeter`,
`curve_bbox_diagonal`, and `curve_bbox_aspect_ratio` extend bounding-box
diagnostics; `curve_segment_length_mean`, `curve_segment_length_max`,
`curve_segment_length_min`, `curve_segment_length_variance`, and
`curve_segment_length_std` add segment-length statistics;
`curve_segment_length_range`, `curve_segment_length_ratio`,
`curve_segment_length_cv`, `curve_segment_length_energy`, and
`curve_segment_length_mad` extend segment-length diagnostics;
`curve_curvature_variance`, `curve_curvature_range`,
`curve_curvature_absolute_mean`, `curve_curvature_energy`, and
`curve_curvature_mad` extend curvature diagnostics;
`curve_turning_angle_mean`, `curve_turning_angle_max`,
`curve_turning_angle_sum`, `curve_turning_angle_variance`, and
`curve_turning_angle_std` cover turning-angle statistics;
`curve_turning_angle_mean_loss`, `curve_turning_angle_max_loss`,
`curve_turning_angle_sum_loss`, `curve_turning_angle_variance_loss`, and
`curve_turning_angle_std_loss` compare turning-angle statistics;
`curve_turning_angle_min_loss`, `curve_turning_angle_energy_loss`,
`curve_turning_angle_mad_loss`, `curve_turning_angle_cv_loss`, and
`curve_turning_angle_range_loss` extend turning-angle comparisons;
`curve_turning_angle_min`, `curve_turning_angle_energy`,
`curve_turning_angle_mad`, `curve_turning_angle_cv`, and
`curve_turning_angle_range` extend turning-angle diagnostics;
`curve_segment_angle_mean`, `curve_segment_angle_max`,
`curve_segment_angle_min`, `curve_segment_angle_variance`, and
`curve_segment_angle_std` cover segment orientations;
`curve_segment_angle_mean_loss`, `curve_segment_angle_max_loss`,
`curve_segment_angle_min_loss`, `curve_segment_angle_variance_loss`, and
`curve_segment_angle_std_loss` compare segment-orientation statistics;
`curve_segment_angle_range_loss`, `curve_segment_angle_energy_loss`,
`curve_segment_angle_mad_loss`, `curve_segment_angle_cv_loss`, and
`curve_segment_angle_absolute_mean_loss` extend segment-orientation
comparisons; `curve_segment_angle_l1_regularization_loss`,
`curve_segment_angle_l2_regularization_loss`,
`curve_segment_angle_euclidean_regularization_loss`,
`curve_segment_angle_max_regularization_loss`, and
`curve_segment_angle_range_regularization_loss` add orientation
regularization; `curve_speed_mean_loss`, `curve_speed_max_loss`,
`curve_speed_min_loss`, `curve_speed_variance_loss`, and
`curve_speed_std_loss` compare segment speeds; `curve_speed_range_loss`,
`curve_speed_energy_loss`, `curve_speed_mad_loss`, `curve_speed_cv_loss`,
and `curve_speed_ratio_loss` extend speed comparisons;
`curve_speed_l1_regularization_loss`,
`curve_speed_l2_regularization_loss`,
`curve_speed_euclidean_regularization_loss`,
`curve_speed_max_regularization_loss`, and
`curve_speed_range_regularization_loss` add speed regularization;
`curve_segment_angle_range`, `curve_segment_angle_energy`,
`curve_segment_angle_mad`, `curve_segment_angle_cv`, and
`curve_segment_angle_absolute_mean` extend segment-orientation diagnostics;
`curve_speed_mean`, `curve_speed_max`, `curve_speed_min`,
`curve_speed_variance`, and `curve_speed_std` measure segment speeds;
`curve_speed_range`, `curve_speed_energy`, `curve_speed_mad`,
`curve_speed_cv`, and `curve_speed_ratio` extend speed diagnostics;
`curve_acceleration_mean`, `curve_acceleration_max`,
`curve_acceleration_min`, `curve_acceleration_variance`, and
`curve_acceleration_std` measure speed changes;
`curve_acceleration_range`, `curve_acceleration_energy`,
`curve_acceleration_mad`, `curve_acceleration_cv`, and
`curve_acceleration_absolute_mean` extend acceleration diagnostics;
`curve_jerk_mean`, `curve_jerk_max`, `curve_jerk_min`,
`curve_jerk_variance`, and `curve_jerk_std` measure acceleration changes;
`curve_jerk_mean_loss`, `curve_jerk_max_loss`, `curve_jerk_min_loss`,
`curve_jerk_variance_loss`, and `curve_jerk_std_loss` compare jerk
statistics; `curve_jerk_range`, `curve_jerk_energy`, `curve_jerk_mad`,
`curve_jerk_cv`, and `curve_jerk_absolute_mean` extend jerk diagnostics;
`curve_snap_mean`, `curve_snap_max`, `curve_snap_min`,
`curve_snap_variance`, and `curve_snap_std` measure jerk changes;
`curve_crackle_mean`, `curve_crackle_max`, `curve_crackle_min`,
`curve_crackle_variance`, and `curve_crackle_std` measure snap changes;
`curve_pop_mean`, `curve_pop_max`, `curve_pop_min`,
`curve_pop_variance`, and `curve_pop_std` measure crackle changes;
`curve_drop_mean`, `curve_drop_max`, `curve_drop_min`,
`curve_drop_variance`, and `curve_drop_std` measure pop changes;
`curve_lock_mean`, `curve_lock_max`, `curve_lock_min`,
`curve_lock_variance`, and `curve_lock_std` measure drop changes;
`curve_lock_mean_loss`, `curve_lock_max_loss`, `curve_lock_min_loss`,
`curve_lock_variance_loss`, and `curve_lock_std_loss` compare lock
statistics; `curve_lock_range`, `curve_lock_energy`, `curve_lock_mad`,
`curve_lock_cv`, and `curve_lock_absolute_mean` extend lock diagnostics;
`curve_absolute_area`, `curve_bbox_fill_ratio`, `curve_chord_diagonal_ratio`,
`curve_length_perimeter_ratio`, and `curve_length_diagonal_ratio` add
curve geometry ratios; `curve_absolute_area_loss`,
`curve_bbox_fill_ratio_loss`, `curve_chord_diagonal_ratio_loss`,
`curve_length_perimeter_ratio_loss`, and
`curve_length_diagonal_ratio_loss` compare curve geometry ratios;
`curve_absolute_area_regularization_loss`,
`curve_bbox_fill_ratio_regularization_loss`,
`curve_chord_diagonal_ratio_regularization_loss`,
`curve_length_perimeter_ratio_regularization_loss`, and
`curve_length_diagonal_ratio_regularization_loss` regularize curve geometry
ratios; `curve_bbox_center_x`, `curve_bbox_center_y`,
`curve_bbox_center_norm`, `curve_centroid_bbox_center_distance`, and
`curve_bbox_eccentricity` add bounding-box geometry metrics;
`curve_bbox_center_x_loss`, `curve_bbox_center_norm_loss`,
`curve_centroid_bbox_center_distance_loss`, and
`curve_bbox_eccentricity_loss` compare center/eccentricity geometry, and
`curve_bbox_center_x_regularization_loss` regularizes the horizontal center;
`curve_bbox_center_y_regularization_loss`,
`curve_bbox_center_norm_regularization_loss`,
`curve_centroid_bbox_center_distance_regularization_loss`,
`curve_bbox_eccentricity_regularization_loss`, and
`curve_bbox_aspect_ratio_regularization_loss` regularize bounding-box
geometry; `curve_slope_skewness`, `curve_slope_kurtosis`,
`curve_speed_skewness`, `curve_speed_kurtosis`, and
`curve_curvature_skewness` add distribution-shape diagnostics;
`curve_curvature_kurtosis`, `curve_segment_length_skewness`,
`curve_segment_length_kurtosis`, `curve_turning_angle_skewness`, and
`curve_turning_angle_kurtosis` extend distribution-shape diagnostics;
`curve_slope_skewness_loss`, `curve_slope_kurtosis_loss`,
`curve_speed_skewness_loss`, `curve_speed_kurtosis_loss`, and
`curve_curvature_skewness_loss` compare distribution-shape statistics;
`curve_curvature_kurtosis_loss`, `curve_segment_length_skewness_loss`,
`curve_segment_length_kurtosis_loss`, `curve_turning_angle_skewness_loss`,
and `curve_turning_angle_kurtosis_loss` extend shape comparisons;
`curve_lock_range_loss`, `curve_lock_energy_loss`, `curve_lock_mad_loss`,
`curve_lock_cv_loss`, and `curve_lock_absolute_mean_loss` extend lock
comparisons; `curve_lock_l1_regularization_loss`,
`curve_lock_l2_regularization_loss`,
`curve_lock_euclidean_regularization_loss`,
`curve_lock_max_regularization_loss`, and
`curve_lock_range_regularization_loss` add lock regularization;
`curve_drop_mean_loss`, `curve_drop_max_loss`, `curve_drop_min_loss`,
`curve_drop_variance_loss`, and `curve_drop_std_loss` compare drop
statistics; `curve_drop_range`, `curve_drop_energy`, `curve_drop_mad`,
`curve_drop_cv`, and `curve_drop_absolute_mean` extend drop diagnostics;
`curve_drop_range_loss`, `curve_drop_energy_loss`, `curve_drop_mad_loss`,
`curve_drop_cv_loss`, and `curve_drop_absolute_mean_loss` extend drop
comparisons; `curve_drop_l1_regularization_loss`,
`curve_drop_l2_regularization_loss`,
`curve_drop_euclidean_regularization_loss`,
`curve_drop_max_regularization_loss`, and
`curve_drop_range_regularization_loss` add drop regularization;
`curve_pop_mean_loss`, `curve_pop_max_loss`, `curve_pop_min_loss`,
`curve_pop_variance_loss`, and `curve_pop_std_loss` compare pop
statistics; `curve_pop_range`, `curve_pop_energy`, `curve_pop_mad`,
`curve_pop_cv`, and `curve_pop_absolute_mean` extend pop diagnostics;
`curve_pop_range_loss`, `curve_pop_energy_loss`, `curve_pop_mad_loss`,
`curve_pop_cv_loss`, and `curve_pop_absolute_mean_loss` extend pop
comparisons; `curve_pop_l1_regularization_loss`,
`curve_pop_l2_regularization_loss`,
`curve_pop_euclidean_regularization_loss`,
`curve_pop_max_regularization_loss`, and
`curve_pop_range_regularization_loss` add pop regularization;
`curve_crackle_mean_loss`, `curve_crackle_max_loss`,
`curve_crackle_min_loss`, `curve_crackle_variance_loss`, and
`curve_crackle_std_loss` compare crackle statistics;
`curve_crackle_range`, `curve_crackle_energy`, `curve_crackle_mad`,
`curve_crackle_cv`, and `curve_crackle_absolute_mean` extend crackle
diagnostics; `curve_crackle_range_loss`, `curve_crackle_energy_loss`,
`curve_crackle_mad_loss`, `curve_crackle_cv_loss`, and
`curve_crackle_absolute_mean_loss` extend crackle comparisons;
`curve_crackle_l1_regularization_loss`,
`curve_crackle_l2_regularization_loss`,
`curve_crackle_euclidean_regularization_loss`,
`curve_crackle_max_regularization_loss`, and
`curve_crackle_range_regularization_loss` add crackle regularization;
`curve_snap_mean_loss`, `curve_snap_max_loss`, `curve_snap_min_loss`,
`curve_snap_variance_loss`, and `curve_snap_std_loss` compare snap
statistics; `curve_snap_range`, `curve_snap_energy`, `curve_snap_mad`,
`curve_snap_cv`, and `curve_snap_absolute_mean` extend snap diagnostics;
`curve_snap_range_loss`, `curve_snap_energy_loss`, `curve_snap_mad_loss`,
`curve_snap_cv_loss`, and `curve_snap_absolute_mean_loss` extend snap
comparisons; `curve_snap_l1_regularization_loss`,
`curve_snap_l2_regularization_loss`,
`curve_snap_euclidean_regularization_loss`,
`curve_snap_max_regularization_loss`, and
`curve_snap_range_regularization_loss` add snap regularization;
`curve_jerk_range_loss`, `curve_jerk_energy_loss`, `curve_jerk_mad_loss`,
`curve_jerk_cv_loss`, and `curve_jerk_absolute_mean_loss` extend jerk
comparisons; `curve_jerk_l1_regularization_loss`,
`curve_jerk_l2_regularization_loss`,
`curve_jerk_euclidean_regularization_loss`,
`curve_jerk_max_regularization_loss`, and
`curve_jerk_range_regularization_loss` add jerk regularization;
`curve_acceleration_mean_loss`, `curve_acceleration_max_loss`,
`curve_acceleration_min_loss`, `curve_acceleration_variance_loss`, and
`curve_acceleration_std_loss` compare acceleration statistics;
`curve_acceleration_range_loss`, `curve_acceleration_energy_loss`,
`curve_acceleration_mad_loss`, `curve_acceleration_cv_loss`, and
`curve_acceleration_absolute_mean_loss` extend acceleration comparisons;
`curve_acceleration_l1_regularization_loss`,
`curve_acceleration_l2_regularization_loss`,
`curve_acceleration_euclidean_regularization_loss`,
`curve_acceleration_max_regularization_loss`, and
`curve_acceleration_range_regularization_loss` add acceleration
regularization; `vector_l1_norm`, `vector_l2_norm`, `vector_linf_norm`,
`vector_cosine_similarity`, and `vector_cosine_distance` cover vector
geometry; `vector_l1_loss`, `vector_l2_loss`, `vector_rmse_loss`,
`vector_max_error`, and `vector_cosine_loss` provide vector objectives;
`vector_mape_loss`, `vector_smape_loss`, `vector_r2_loss`,
`vector_explained_variance_loss`, and `vector_msle_loss` add relative-error
objectives;
`vector_l1_regularization_loss`, `vector_l2_regularization_loss`,
`vector_euclidean_regularization_loss`, `vector_max_regularization_loss`, and
`vector_range_regularization_loss` add vector regularization;
`vector_huber_loss`, `vector_pseudo_huber_loss`, `vector_log_cosh_loss`,
`vector_charbonnier_loss`, and `vector_pinball_loss` add robust vector
objectives;
`matrix_l1_loss`, `matrix_l2_loss`, `matrix_frobenius_loss`,
`matrix_max_error`, and `matrix_cosine_loss` add matrix objectives;
`matrix_mape_loss`, `matrix_smape_loss`, `matrix_r2_loss`,
`matrix_explained_variance_loss`, and `matrix_msle_loss` add relative-error
objectives;
`matrix_huber_loss`, `matrix_pseudo_huber_loss`, `matrix_log_cosh_loss`,
`matrix_charbonnier_loss`, and `matrix_pinball_loss` add robust matrix
objectives;
`matrix_symmetry_loss`, `matrix_diagonal_loss`,
`matrix_off_diagonal_loss`, `matrix_l1_regularization_loss`, and
`matrix_frobenius_regularization_loss` add structural objectives;
`matrix_l2_regularization_loss`, `matrix_max_regularization_loss`,
`matrix_range_regularization_loss`, `matrix_diagonal_regularization_loss`,
and `matrix_off_diagonal_regularization_loss` add matrix regularization;
`tensor_l1_loss`, `tensor_l2_loss`, `tensor_rmse_loss`, `tensor_max_error`,
and `tensor_cosine_loss` add tensor-wide objectives; `tensor_mape_loss`,
`tensor_smape_loss`, `tensor_r2_loss`, `tensor_explained_variance_loss`, and
`tensor_msle_loss` add relative-error objectives;
`tensor_l1_regularization_loss`, `tensor_l2_regularization_loss`,
`tensor_frobenius_regularization_loss`, `tensor_max_regularization_loss`, and
`tensor_range_regularization_loss` add tensor regularization;
`tensor_huber_loss`, `tensor_pseudo_huber_loss`, `tensor_log_cosh_loss`,
`tensor_charbonnier_loss`, and `tensor_pinball_loss` add robust tensor
objectives;
`vector_angle`, `vector_l1_distance`, `vector_l2_distance`,
`vector_linf_distance`, and `vector_relative_error` add vector diagnostics;
`vector_positive_count`, `vector_negative_count`, `vector_zero_count`,
`vector_nonzero_count`, and `vector_absolute_max` add vector count
diagnostics; `vector_sum`, `vector_range`, `vector_absolute_mean`,
`vector_positive_ratio`, and `vector_negative_ratio` add vector summaries;
`vector_mae`, `vector_mse`, `vector_rmse`, `vector_mape`, and `vector_smape`
measure vector prediction error; `vector_bias`, `vector_max_abs_error`,
`vector_r2_score`, `vector_explained_variance`, and `vector_msle` extend
vector error diagnostics;
`matrix_frobenius_norm`, `matrix_entrywise_mean`, `matrix_entrywise_std`,
`matrix_max_abs`, and `matrix_trace` add matrix diagnostics;
`matrix_l1_distance`, `matrix_l2_distance`, `matrix_frobenius_distance`,
`matrix_relative_error`, and `matrix_cosine_similarity` compare matrices;
`matrix_mae`, `matrix_mse`, `matrix_rmse`, `matrix_mape`, and `matrix_smape`
measure matrix prediction error; `matrix_bias`, `matrix_max_abs_error`,
`matrix_r2_score`, `matrix_explained_variance`, and `matrix_msle` extend
matrix error diagnostics;
`matrix_diagonal_mean`, `matrix_off_diagonal_mean`, `matrix_symmetry_error`,
`matrix_positive_ratio`, and `matrix_negative_ratio` add structure metrics;
`matrix_positive_count`, `matrix_negative_count`, `matrix_zero_count`,
`matrix_nonzero_count`, and `matrix_entrywise_sum` add count/sum
diagnostics; `matrix_zero_ratio`, `matrix_nonzero_ratio`, `matrix_midrange`,
`matrix_absolute_min`, and `matrix_range` add summary diagnostics;
`matrix_diagonal_std`, `matrix_diagonal_max`, `matrix_diagonal_min`,
`matrix_off_diagonal_std`, and `matrix_absolute_mean` add diagonal and
magnitude diagnostics; `matrix_diagonal_variance`, `matrix_diagonal_range`,
`matrix_off_diagonal_max`, `matrix_off_diagonal_min`, and
`matrix_off_diagonal_range` add spread diagnostics; `tensor_mean`,
`tensor_variance`, `tensor_std`, `tensor_l1_norm`, and `tensor_l2_norm` add
tensor-wide statistics; `tensor_l1_distance`, `tensor_l2_distance`,
`tensor_frobenius_distance`, `tensor_relative_error`, and
`tensor_cosine_similarity` compare tensors; `tensor_mae`, `tensor_mse`,
`tensor_rmse`, `tensor_mape`, and `tensor_smape` measure tensor prediction
error; `tensor_bias`, `tensor_max_abs_error`, `tensor_r2_score`,
`tensor_explained_variance`, and `tensor_msle` extend tensor error
diagnostics; `point_distance_mean`, `point_distance_variance`,
`point_distance_std`, `point_distance_max`, and `point_distance_min` cover
point-cloud distance statistics; `point_centroid_norm`, `point_spread`,
`point_radius_max`, `point_bbox_diagonal`, and `point_bbox_volume` add
point-cloud geometry; `point_nearest_neighbor_mean`,
`point_nearest_neighbor_min`, `point_nearest_neighbor_max`,
`point_farthest_neighbor_mean`, and `point_farthest_neighbor_min` add
neighbor-distance diagnostics; `tensor_max`, `tensor_min`,
`tensor_range`, `tensor_absolute_mean`, and `tensor_positive_ratio` summarize
tensor entries; `tensor_positive_count`, `tensor_negative_count`,
`tensor_zero_count`, `tensor_nonzero_count`, and `tensor_absolute_max`
extend tensor counting diagnostics; `tensor_negative_ratio`,
`tensor_zero_ratio`, `tensor_nonzero_ratio`, `tensor_absolute_min`, and
`tensor_midrange` add tensor summary diagnostics;
`embedding_pairwise_cosine_std_loss`, `embedding_pairwise_cosine_max_loss`,
`embedding_centroid_norm_loss`, `embedding_centroid_distance_loss`, and
`embedding_variance_loss` add embedding regularization;
`embedding_pairwise_cosine_variance_loss`,
`embedding_centroid_cosine_mean_loss`, `embedding_centroid_cosine_min_loss`,
`embedding_centroid_cosine_max_loss`, and
`embedding_centroid_cosine_std_loss` add centroid-similarity objectives;
`embedding_alignment_loss`, `embedding_uniformity_loss`,
`embedding_positive_similarity_loss`, `embedding_negative_similarity_loss`,
and `embedding_similarity_gap_loss` provide contrastive objectives;
`embedding_retrieval_infonce_loss`, `embedding_retrieval_margin_loss`,
`embedding_retrieval_triplet_loss`, `embedding_retrieval_binary_loss`, and
`embedding_retrieval_separation_loss` add retrieval objectives;
`embedding_cosine_loss`, `embedding_l2_loss`, `embedding_centroid_loss`,
`embedding_pairwise_cosine_loss`, and `embedding_cosine_margin_loss` provide
embedding objectives; `signal_l1`, `signal_l2`, `signal_rmse`, `signal_cosine_loss`,
and `signal_snr_loss` provide signal objectives; `signal_gradient_loss`,
`signal_smoothness_loss`, `signal_energy_loss`, `signal_peak_loss`, and
`signal_dynamic_range_loss` add regularization terms; `histogram_l1_loss`,
`histogram_l2_loss`, `histogram_cross_entropy_loss`, `histogram_kl_loss`, and
`histogram_jensen_shannon_loss` compare histograms;
`histogram_chi_square_loss`, `histogram_bhattacharyya_loss`,
`histogram_hellinger_loss`, `histogram_total_variation_loss`, and
`histogram_overlap_loss` add distance-based losses. `ordinal_binary`, `ordinal_mse`,
`coral`, `earth_mover`, and `ordinal_ce` cover ordinal regression. `cosface`, `arcface`, `sphereface`, and
`angular_softmax` provide angular-margin classification losses, and `center`
penalizes distance to class centers. `bce_with_logits`, `class_balanced_bce`,
`asymmetric_focal`, `multilabel_soft_margin`, and `focal_bce` cover multilabel
objectives. `balanced_softmax`, `class_balanced_focal`, and weighted
cross-entropy variants handle class imbalance. `symmetric_crossentropy`,
`generalized_crossentropy`, `taylor_crossentropy`, `normalized_crossentropy`,
and `bi_tempered` target noisy labels. `keypoint_l1`, `keypoint_l2`,
`keypoint_distance_loss`, `wing_loss`, and `oks_loss` cover pose regression;
`keypoint_huber`, `keypoint_log_cosh`, `keypoint_pseudo_huber`,
`keypoint_charbonnier`, and `keypoint_geman_mcclure` add robust variants.
`gram_matrix`, `content_loss`, `style_loss`, `style_transfer_loss`, and
`color_loss` cover neural style transfer. `adversarial_loss`, `generator_loss`,
`discriminator_loss`, `wasserstein_loss`, and `hinge_gan_loss` cover GAN
training; `least_squares_generator_loss`,
`least_squares_discriminator_loss`, `relativistic_generator_loss`,
`relativistic_discriminator_loss`, and `boundary_equilibrium_loss` add LSGAN,
RaLSGAN, and BEGAN objectives; `feature_matching_loss`, `dragan_loss`,
`wasserstein_generator_loss`, `wasserstein_discriminator_loss`, and
`non_saturating_generator_loss` add stabilization objectives; `cycle_consistency_loss`,
`identity_loss`, `perceptual_loss`, `feature_consistency_loss`, and `cycle_gan_loss`
cover CycleGAN training; `depth_l1`, `depth_l2`, `berhu`, `silog`, and
`scale_invariant_loss` cover depth regression. `abs_relative_error`,
`squared_relative_error`, `depth_rmse`, `depth_log_rmse`, and `depth_accuracy`
cover depth metrics; `endpoint_error`, `angular_error`,
`flow_magnitude_error`, `flow_outlier_rate`, and `flow_accuracy` cover optical
flow; `flow_l1`, `flow_l2`, `endpoint_loss`, `angular_loss`, and
`flow_magnitude_loss` cover flow regression. `chamfer_distance`,
`nearest_neighbor_distance`, `earth_mover_distance`, `pointcloud_l1`, and
`pointcloud_l2` cover point-cloud regression; `chamfer_distance`,
`nearest_neighbor_accuracy`, `pointcloud_rmse`, `pointcloud_mae`, and
`pointcloud_outlier_rate` cover point-cloud metrics. `translation_error`,
`rotation_error`, `pose_error`, `scale_error`, and `registration_accuracy`
cover point-cloud registration; `translation_loss`, `rotation_loss`,
`scale_loss`, `pose_loss`, and `registration_loss` provide registration
objectives. `normal_angular_error`, `normal_accuracy`, `normal_rmse`,
`normal_mae`, and `normal_outlier_rate` cover normal estimation;
`normal_cosine_loss`, `normal_l1`, `normal_l2`, `normal_angular_loss`, and
`normal_consistency_loss` provide normal objectives. `mesh_edge_length`,
`mesh_face_area`, `mesh_face_perimeter`, `mesh_triangle_aspect_ratio`, and
`mesh_surface_area` cover triangle-mesh geometry; `mesh_edge_length_loss`,
`mesh_face_area_loss`, `mesh_perimeter_loss`, `mesh_aspect_ratio_loss`, and
`mesh_surface_area_loss` provide mesh regularization objectives.
`box3d_center_loss`, `box3d_size_loss`, `box3d_heading_loss`,
`box3d_volume_loss`, and `box3d_distance_loss` cover 3D box regression;
`box3d_surface_area_loss`, `box3d_diagonal_loss`,
`box3d_aspect_ratio_loss`, `box3d_center_l1`, and `box3d_size_l1` extend 3D
objectives; `box3d_iou_loss`, `box3d_giou_loss`, `box3d_diou_loss`,
`box3d_heading_cosine_loss`, and `box3d_center_rmse_loss` add overlap-based 3D
losses.
`box3d_center_distance`, `box3d_size_rmse`, `box3d_heading_error`,
`box3d_volume_error`, and `box3d_iou` cover 3D box metrics;
`box3d_surface_area_error`, `box3d_diagonal_error`,
`box3d_aspect_ratio_error`, `box3d_center_rmse`, and `box3d_size_mae` extend
3D diagnostics; `box3d_center_accuracy`, `box3d_size_accuracy`,
`box3d_heading_accuracy`, `box3d_volume_accuracy`, and
`box3d_diagonal_accuracy` add thresholded 3D accuracies; `box3d_iou_accuracy`,
`box3d_iou_outlier_rate`, `box3d_iou_mae`, `box3d_iou_rmse`, and
`box3d_iou_min` add IoU diagnostics; `box3d_iou_max`, `box3d_iou_variance`,
`box3d_iou_std`, `box3d_center_distance_max`, and `box3d_size_error_max` add
batch statistics; `box3d_giou`, `box3d_diou`, `box3d_giou_accuracy`,
`box3d_diou_accuracy`, and `box3d_diou_mae` add GIoU/DIoU diagnostics;
`box3d_giou_mae`, `box3d_giou_min`, `box3d_diou_min`, `box3d_giou_std`, and
`box3d_diou_std` extend GIoU/DIoU statistics. `rotation_matrix_rmse`,
`rotation_matrix_mae`, `rotation_orthogonality_error`,
`rotation_determinant_error`, and `rotation_determinant_accuracy` cover
rotation-matrix validity; `rotation_matrix_l1`, `rotation_matrix_l2`,
`rotation_orthogonality_loss`, `rotation_determinant_loss`, and
`rotation_geodesic_loss` provide rotation objectives. `quaternion_angular_error`,
`quaternion_distance`, `quaternion_norm_error`, `quaternion_accuracy`, and
`quaternion_dot` cover quaternion metrics; `quaternion_l1`, `quaternion_l2`,
`quaternion_cosine_loss`, `quaternion_angular_loss`, and `quaternion_norm_loss`
provide quaternion objectives. `signal_energy`, `root_mean_square`,
`crest_factor`, `rms_error`, and `signal_to_noise_ratio` cover signal
diagnostics; `peak_amplitude`, `average_magnitude`, `dynamic_range`,
`rms_to_peak_ratio`, and `zero_crossing_rate` extend them;
`signal_positive_ratio`, `signal_negative_ratio`, `signal_zero_ratio`,
`signal_gradient_energy`, and `signal_smoothness` add regularity metrics;
`signal_mean_absolute_difference`, `signal_variance`, `signal_covariance`,
`signal_correlation`, and `signal_cosine_similarity` add statistical
comparisons; `histogram_mean`, `histogram_std`, `histogram_entropy`,
`histogram_skewness`, and `histogram_kurtosis` cover weighted histogram
statistics; `histogram_l1_distance`, `histogram_l2_distance`,
`histogram_cross_entropy`, `histogram_kl_divergence`, and
`histogram_jensen_shannon_divergence` compare histograms;
`histogram_chi_square_distance`, `histogram_bhattacharyya_distance`,
`histogram_hellinger_distance`, `histogram_total_variation_distance`, and
`histogram_overlap` add distance and overlap metrics; `point_distance`,
`point_accuracy`, `point_mae`, `point_rmse`, and `point_outlier_rate` cover 2D
point metrics; `point_l1`, `point_l2`, `point_distance_loss`,
`point_rmse_loss`, and `point_margin_loss` provide 2D point objectives;
`embedding_cosine_similarity`, `embedding_cosine_distance`,
`embedding_l2_distance`, `embedding_centroid_distance`, and
`embedding_pairwise_cosine_mean` cover embedding diagnostics;
`embedding_pairwise_cosine_std`, `embedding_pairwise_cosine_max`,
`embedding_pairwise_cosine_min`, `embedding_centroid_norm`, and
`embedding_variance` extend embedding statistics;
`embedding_pairwise_cosine_variance`, `embedding_centroid_cosine_mean`,
`embedding_centroid_cosine_min`, `embedding_centroid_cosine_max`, and
`embedding_centroid_cosine_std` add centroid-similarity diagnostics;
`embedding_alignment`, `embedding_uniformity`,
`embedding_positive_similarity`, `embedding_negative_similarity`, and
`embedding_similarity_gap` cover contrastive diagnostics;
`embedding_retrieval_precision_at_k`, `embedding_retrieval_recall_at_k`,
`embedding_retrieval_mrr`, `embedding_retrieval_map`, and
`embedding_retrieval_accuracy` cover embedding retrieval;
`embedding_retrieval_hit_rate_at_k`, `embedding_retrieval_f1_at_k`,
`embedding_retrieval_mrr_at_k`, `embedding_retrieval_ndcg_at_k`, and
`embedding_retrieval_mean_rank` extend retrieval diagnostics;
`embedding_pairwise_distance_mean`, `embedding_pairwise_distance_variance`,
`embedding_pairwise_distance_std`, `embedding_pairwise_distance_max`, and
`embedding_pairwise_distance_min` cover pairwise distance statistics;
`embedding_pairwise_distance_mean_loss`,
`embedding_pairwise_distance_variance_loss`,
`embedding_pairwise_distance_std_loss`, `embedding_pairwise_distance_max_loss`,
and `embedding_pairwise_distance_min_loss` provide distance regularization.
`curve_length`, `curve_auc`, `curve_gradient_mean`, `curve_gradient_std`, and
`curve_monotonicity` cover curve geometry; `curve_slope_max`,
`curve_slope_min`, `curve_slope_variance`, `curve_curvature_mean`, and
`curve_curvature_max` extend slope/curvature diagnostics;
`curve_slope_range`, `curve_slope_absolute_mean`, `curve_slope_energy`,
`curve_slope_mad`, and `curve_slope_cv` extend slope diagnostics;
`curve_curvature_std`, `curve_chord_length`, `curve_straightness`,
`curve_vertical_range`, and `curve_absolute_slope_max` extend curve
properties; `curve_l1_loss`, `curve_l2_loss`, `curve_rmse_loss`,
`curve_max_error`, and `curve_area_error` provide curve-fitting objectives;
`curve_mape_loss`, `curve_smape_loss`, `curve_r2_loss`,
`curve_explained_variance_loss`, and `curve_msle_loss` add relative-error
objectives; `point_distance_mean_loss`, `point_distance_variance_loss`,
`point_distance_std_loss`, `point_distance_max_loss`, and
`point_distance_min_loss` add point-distance objectives;
`point_centroid_norm_loss`, `point_spread_loss`, `point_radius_max_loss`,
`point_bbox_diagonal_loss`, and `point_bbox_volume_loss` add point-cloud
geometry objectives; `point_nearest_neighbor_mean_loss`,
`point_nearest_neighbor_min_loss`, `point_nearest_neighbor_max_loss`,
`point_farthest_neighbor_mean_loss`, and
`point_farthest_neighbor_min_loss` add neighbor-distance objectives;
`curve_slope_l1_loss`, `curve_slope_l2_loss`, `curve_slope_rmse_loss`,
`curve_slope_cosine_loss`, and `curve_curvature_l1_loss` provide derivative
objectives; `curve_slope_huber_loss`, `curve_slope_pseudo_huber_loss`,
`curve_slope_log_cosh_loss`, `curve_slope_charbonnier_loss`, and
`curve_slope_pinball_loss` add robust slope objectives;
`curve_curvature_huber_loss`, `curve_curvature_pseudo_huber_loss`,
`curve_curvature_log_cosh_loss`, `curve_curvature_charbonnier_loss`, and
`curve_curvature_pinball_loss` add robust curvature objectives;
`curve_slope_mean_loss`, `curve_slope_max_loss`, `curve_slope_min_loss`,
`curve_slope_variance_loss`, and `curve_slope_std_loss` compare slope
statistics;
`curve_curvature_mean_loss`, `curve_curvature_max_loss`,
`curve_curvature_min_loss`, `curve_curvature_variance_loss`, and
`curve_curvature_std_loss` compare curvature statistics; `curve_huber_loss`, `curve_pseudo_huber_loss`,
`curve_log_cosh_loss`, `curve_charbonnier_loss`, and `curve_pinball_loss` add
robust curve objectives; `curve_l1_regularization_loss`,
`curve_l2_regularization_loss`, `curve_euclidean_regularization_loss`,
`curve_max_regularization_loss`, and `curve_range_regularization_loss` add
curve regularization; `curve_slope_l1_regularization_loss`,
`curve_slope_l2_regularization_loss`,
`curve_slope_euclidean_regularization_loss`,
`curve_slope_max_regularization_loss`, and
`curve_slope_range_regularization_loss` add slope regularization;
`curve_curvature_l1_regularization_loss`,
`curve_curvature_l2_regularization_loss`,
`curve_curvature_euclidean_regularization_loss`,
`curve_curvature_max_regularization_loss`, and
`curve_curvature_range_regularization_loss` add curvature regularization;
`curve_signed_area_regularization_loss`,
`curve_centroid_x_regularization_loss`,
`curve_centroid_y_regularization_loss`,
`curve_centroid_norm_regularization_loss`, and
`curve_bbox_area_regularization_loss` add polygon regularization;
`curve_signed_area_loss`, `curve_centroid_y_loss`,
`curve_centroid_norm_loss`, `curve_bbox_area_loss`, and
`curve_bbox_height_loss` compare curve geometry; `curve_bbox_width_loss`,
`curve_bbox_perimeter_loss`, `curve_bbox_diagonal_loss`,
`curve_bbox_aspect_ratio_loss`, and `curve_bbox_center_y_loss` extend
bounding-box comparisons; `curve_segment_length_mean_loss`,
`curve_segment_length_max_loss`, `curve_segment_length_min_loss`,
`curve_segment_length_variance_loss`, and `curve_segment_length_std_loss`
compare segment-length statistics;
`curve_segment_length_l1_regularization_loss`,
`curve_segment_length_l2_regularization_loss`,
`curve_segment_length_euclidean_regularization_loss`,
`curve_segment_length_max_regularization_loss`, and
`curve_segment_length_range_regularization_loss` add segment-length
regularization; `curve_segment_length_huber_loss`,
`curve_segment_length_pseudo_huber_loss`,
`curve_segment_length_log_cosh_loss`,
`curve_segment_length_charbonnier_loss`, and
`curve_segment_length_pinball_loss` add robust segment-length objectives; `curve_mae`, `curve_mse`, `curve_rmse`,
`curve_mape`, and `curve_smape` measure curve prediction error;
`curve_bias`, `curve_max_abs_error`, `curve_r2_score`,
`curve_explained_variance`, and `curve_msle` extend curve error diagnostics;
`curve_signed_area`, `curve_centroid_x`, `curve_centroid_y`,
`curve_centroid_norm`, and `curve_bbox_area` cover polygon geometry;
`curve_bbox_width`, `curve_bbox_height`, `curve_bbox_perimeter`,
`curve_bbox_diagonal`, and `curve_bbox_aspect_ratio` extend bounding-box
diagnostics; `curve_segment_length_mean`, `curve_segment_length_max`,
`curve_segment_length_min`, `curve_segment_length_variance`, and
`curve_segment_length_std` add segment-length statistics;
`curve_segment_length_range`, `curve_segment_length_ratio`,
`curve_segment_length_cv`, `curve_segment_length_energy`, and
`curve_segment_length_mad` extend segment-length diagnostics;
`curve_curvature_variance`, `curve_curvature_range`,
`curve_curvature_absolute_mean`, `curve_curvature_energy`, and
`curve_curvature_mad` extend curvature diagnostics;
`curve_turning_angle_mean`, `curve_turning_angle_max`,
`curve_turning_angle_sum`, `curve_turning_angle_variance`, and
`curve_turning_angle_std` cover turning-angle statistics;
`curve_turning_angle_mean_loss`, `curve_turning_angle_max_loss`,
`curve_turning_angle_sum_loss`, `curve_turning_angle_variance_loss`, and
`curve_turning_angle_std_loss` compare turning-angle statistics;
`curve_turning_angle_min_loss`, `curve_turning_angle_energy_loss`,
`curve_turning_angle_mad_loss`, `curve_turning_angle_cv_loss`, and
`curve_turning_angle_range_loss` extend turning-angle comparisons;
`curve_turning_angle_min`, `curve_turning_angle_energy`,
`curve_turning_angle_mad`, `curve_turning_angle_cv`, and
`curve_turning_angle_range` extend turning-angle diagnostics;
`curve_segment_angle_mean`, `curve_segment_angle_max`,
`curve_segment_angle_min`, `curve_segment_angle_variance`, and
`curve_segment_angle_std` cover segment orientations;
`curve_segment_angle_mean_loss`, `curve_segment_angle_max_loss`,
`curve_segment_angle_min_loss`, `curve_segment_angle_variance_loss`, and
`curve_segment_angle_std_loss` compare segment-orientation statistics;
`curve_segment_angle_range_loss`, `curve_segment_angle_energy_loss`,
`curve_segment_angle_mad_loss`, `curve_segment_angle_cv_loss`, and
`curve_segment_angle_absolute_mean_loss` extend segment-orientation
comparisons; `curve_segment_angle_l1_regularization_loss`,
`curve_segment_angle_l2_regularization_loss`,
`curve_segment_angle_euclidean_regularization_loss`,
`curve_segment_angle_max_regularization_loss`, and
`curve_segment_angle_range_regularization_loss` add orientation
regularization; `curve_speed_mean_loss`, `curve_speed_max_loss`,
`curve_speed_min_loss`, `curve_speed_variance_loss`, and
`curve_speed_std_loss` compare segment speeds; `curve_speed_range_loss`,
`curve_speed_energy_loss`, `curve_speed_mad_loss`, `curve_speed_cv_loss`,
and `curve_speed_ratio_loss` extend speed comparisons;
`curve_speed_l1_regularization_loss`,
`curve_speed_l2_regularization_loss`,
`curve_speed_euclidean_regularization_loss`,
`curve_speed_max_regularization_loss`, and
`curve_speed_range_regularization_loss` add speed regularization;
`curve_segment_angle_range`, `curve_segment_angle_energy`,
`curve_segment_angle_mad`, `curve_segment_angle_cv`, and
`curve_segment_angle_absolute_mean` extend segment-orientation diagnostics;
`curve_speed_mean`, `curve_speed_max`, `curve_speed_min`,
`curve_speed_variance`, and `curve_speed_std` measure segment speeds;
`curve_speed_range`, `curve_speed_energy`, `curve_speed_mad`,
`curve_speed_cv`, and `curve_speed_ratio` extend speed diagnostics;
`curve_acceleration_mean`, `curve_acceleration_max`,
`curve_acceleration_min`, `curve_acceleration_variance`, and
`curve_acceleration_std` measure speed changes;
`curve_acceleration_range`, `curve_acceleration_energy`,
`curve_acceleration_mad`, `curve_acceleration_cv`, and
`curve_acceleration_absolute_mean` extend acceleration diagnostics;
`curve_jerk_mean`, `curve_jerk_max`, `curve_jerk_min`,
`curve_jerk_variance`, and `curve_jerk_std` measure acceleration changes;
`curve_jerk_mean_loss`, `curve_jerk_max_loss`, `curve_jerk_min_loss`,
`curve_jerk_variance_loss`, and `curve_jerk_std_loss` compare jerk
statistics; `curve_jerk_range`, `curve_jerk_energy`, `curve_jerk_mad`,
`curve_jerk_cv`, and `curve_jerk_absolute_mean` extend jerk diagnostics;
`curve_snap_mean`, `curve_snap_max`, `curve_snap_min`,
`curve_snap_variance`, and `curve_snap_std` measure jerk changes;
`curve_crackle_mean`, `curve_crackle_max`, `curve_crackle_min`,
`curve_crackle_variance`, and `curve_crackle_std` measure snap changes;
`curve_pop_mean`, `curve_pop_max`, `curve_pop_min`,
`curve_pop_variance`, and `curve_pop_std` measure crackle changes;
`curve_drop_mean`, `curve_drop_max`, `curve_drop_min`,
`curve_drop_variance`, and `curve_drop_std` measure pop changes;
`curve_lock_mean`, `curve_lock_max`, `curve_lock_min`,
`curve_lock_variance`, and `curve_lock_std` measure drop changes;
`curve_lock_mean_loss`, `curve_lock_max_loss`, `curve_lock_min_loss`,
`curve_lock_variance_loss`, and `curve_lock_std_loss` compare lock
statistics; `curve_lock_range`, `curve_lock_energy`, `curve_lock_mad`,
`curve_lock_cv`, and `curve_lock_absolute_mean` extend lock diagnostics;
`curve_absolute_area`, `curve_bbox_fill_ratio`, `curve_chord_diagonal_ratio`,
`curve_length_perimeter_ratio`, and `curve_length_diagonal_ratio` add
curve geometry ratios; `curve_absolute_area_loss`,
`curve_bbox_fill_ratio_loss`, `curve_chord_diagonal_ratio_loss`,
`curve_length_perimeter_ratio_loss`, and
`curve_length_diagonal_ratio_loss` compare curve geometry ratios;
`curve_absolute_area_regularization_loss`,
`curve_bbox_fill_ratio_regularization_loss`,
`curve_chord_diagonal_ratio_regularization_loss`,
`curve_length_perimeter_ratio_regularization_loss`, and
`curve_length_diagonal_ratio_regularization_loss` regularize curve geometry
ratios; `curve_bbox_center_x`, `curve_bbox_center_y`,
`curve_bbox_center_norm`, `curve_centroid_bbox_center_distance`, and
`curve_bbox_eccentricity` add bounding-box geometry metrics;
`curve_bbox_center_x_loss`, `curve_bbox_center_norm_loss`,
`curve_centroid_bbox_center_distance_loss`, and
`curve_bbox_eccentricity_loss` compare center/eccentricity geometry, and
`curve_bbox_center_x_regularization_loss` regularizes the horizontal center;
`curve_bbox_center_y_regularization_loss`,
`curve_bbox_center_norm_regularization_loss`,
`curve_centroid_bbox_center_distance_regularization_loss`,
`curve_bbox_eccentricity_regularization_loss`, and
`curve_bbox_aspect_ratio_regularization_loss` regularize bounding-box
geometry; `curve_slope_skewness`, `curve_slope_kurtosis`,
`curve_speed_skewness`, `curve_speed_kurtosis`, and
`curve_curvature_skewness` add distribution-shape diagnostics;
`curve_curvature_kurtosis`, `curve_segment_length_skewness`,
`curve_segment_length_kurtosis`, `curve_turning_angle_skewness`, and
`curve_turning_angle_kurtosis` extend distribution-shape diagnostics;
`curve_slope_skewness_loss`, `curve_slope_kurtosis_loss`,
`curve_speed_skewness_loss`, `curve_speed_kurtosis_loss`, and
`curve_curvature_skewness_loss` compare distribution-shape statistics;
`curve_curvature_kurtosis_loss`, `curve_segment_length_skewness_loss`,
`curve_segment_length_kurtosis_loss`, `curve_turning_angle_skewness_loss`,
and `curve_turning_angle_kurtosis_loss` extend shape comparisons;
`curve_lock_range_loss`, `curve_lock_energy_loss`, `curve_lock_mad_loss`,
`curve_lock_cv_loss`, and `curve_lock_absolute_mean_loss` extend lock
comparisons; `curve_lock_l1_regularization_loss`,
`curve_lock_l2_regularization_loss`,
`curve_lock_euclidean_regularization_loss`,
`curve_lock_max_regularization_loss`, and
`curve_lock_range_regularization_loss` add lock regularization;
`curve_drop_mean_loss`, `curve_drop_max_loss`, `curve_drop_min_loss`,
`curve_drop_variance_loss`, and `curve_drop_std_loss` compare drop
statistics; `curve_drop_range`, `curve_drop_energy`, `curve_drop_mad`,
`curve_drop_cv`, and `curve_drop_absolute_mean` extend drop diagnostics;
`curve_drop_range_loss`, `curve_drop_energy_loss`, `curve_drop_mad_loss`,
`curve_drop_cv_loss`, and `curve_drop_absolute_mean_loss` extend drop
comparisons; `curve_drop_l1_regularization_loss`,
`curve_drop_l2_regularization_loss`,
`curve_drop_euclidean_regularization_loss`,
`curve_drop_max_regularization_loss`, and
`curve_drop_range_regularization_loss` add drop regularization;
`curve_pop_mean_loss`, `curve_pop_max_loss`, `curve_pop_min_loss`,
`curve_pop_variance_loss`, and `curve_pop_std_loss` compare pop
statistics; `curve_pop_range`, `curve_pop_energy`, `curve_pop_mad`,
`curve_pop_cv`, and `curve_pop_absolute_mean` extend pop diagnostics;
`curve_pop_range_loss`, `curve_pop_energy_loss`, `curve_pop_mad_loss`,
`curve_pop_cv_loss`, and `curve_pop_absolute_mean_loss` extend pop
comparisons; `curve_pop_l1_regularization_loss`,
`curve_pop_l2_regularization_loss`,
`curve_pop_euclidean_regularization_loss`,
`curve_pop_max_regularization_loss`, and
`curve_pop_range_regularization_loss` add pop regularization;
`curve_crackle_mean_loss`, `curve_crackle_max_loss`,
`curve_crackle_min_loss`, `curve_crackle_variance_loss`, and
`curve_crackle_std_loss` compare crackle statistics;
`curve_crackle_range`, `curve_crackle_energy`, `curve_crackle_mad`,
`curve_crackle_cv`, and `curve_crackle_absolute_mean` extend crackle
diagnostics; `curve_crackle_range_loss`, `curve_crackle_energy_loss`,
`curve_crackle_mad_loss`, `curve_crackle_cv_loss`, and
`curve_crackle_absolute_mean_loss` extend crackle comparisons;
`curve_crackle_l1_regularization_loss`,
`curve_crackle_l2_regularization_loss`,
`curve_crackle_euclidean_regularization_loss`,
`curve_crackle_max_regularization_loss`, and
`curve_crackle_range_regularization_loss` add crackle regularization;
`curve_snap_mean_loss`, `curve_snap_max_loss`, `curve_snap_min_loss`,
`curve_snap_variance_loss`, and `curve_snap_std_loss` compare snap
statistics; `curve_snap_range`, `curve_snap_energy`, `curve_snap_mad`,
`curve_snap_cv`, and `curve_snap_absolute_mean` extend snap diagnostics;
`curve_snap_range_loss`, `curve_snap_energy_loss`, `curve_snap_mad_loss`,
`curve_snap_cv_loss`, and `curve_snap_absolute_mean_loss` extend snap
comparisons; `curve_snap_l1_regularization_loss`,
`curve_snap_l2_regularization_loss`,
`curve_snap_euclidean_regularization_loss`,
`curve_snap_max_regularization_loss`, and
`curve_snap_range_regularization_loss` add snap regularization;
`curve_jerk_range_loss`, `curve_jerk_energy_loss`, `curve_jerk_mad_loss`,
`curve_jerk_cv_loss`, and `curve_jerk_absolute_mean_loss` extend jerk
comparisons; `curve_jerk_l1_regularization_loss`,
`curve_jerk_l2_regularization_loss`,
`curve_jerk_euclidean_regularization_loss`,
`curve_jerk_max_regularization_loss`, and
`curve_jerk_range_regularization_loss` add jerk regularization;
`curve_acceleration_mean_loss`, `curve_acceleration_max_loss`,
`curve_acceleration_min_loss`, `curve_acceleration_variance_loss`, and
`curve_acceleration_std_loss` compare acceleration statistics;
`curve_acceleration_range_loss`, `curve_acceleration_energy_loss`,
`curve_acceleration_mad_loss`, `curve_acceleration_cv_loss`, and
`curve_acceleration_absolute_mean_loss` extend acceleration comparisons;
`curve_acceleration_l1_regularization_loss`,
`curve_acceleration_l2_regularization_loss`,
`curve_acceleration_euclidean_regularization_loss`,
`curve_acceleration_max_regularization_loss`, and
`curve_acceleration_range_regularization_loss` add acceleration
regularization; `vector_l1_norm`, `vector_l2_norm`, `vector_linf_norm`,
`vector_cosine_similarity`, and `vector_cosine_distance` cover vector
geometry; `vector_l1_loss`, `vector_l2_loss`, `vector_rmse_loss`,
`vector_max_error`, and `vector_cosine_loss` provide vector objectives;
`vector_mape_loss`, `vector_smape_loss`, `vector_r2_loss`,
`vector_explained_variance_loss`, and `vector_msle_loss` add relative-error
objectives;
`vector_l1_regularization_loss`, `vector_l2_regularization_loss`,
`vector_euclidean_regularization_loss`, `vector_max_regularization_loss`, and
`vector_range_regularization_loss` add vector regularization;
`vector_huber_loss`, `vector_pseudo_huber_loss`, `vector_log_cosh_loss`,
`vector_charbonnier_loss`, and `vector_pinball_loss` add robust vector
objectives;
`matrix_l1_loss`, `matrix_l2_loss`, `matrix_frobenius_loss`,
`matrix_max_error`, and `matrix_cosine_loss` add matrix objectives;
`matrix_mape_loss`, `matrix_smape_loss`, `matrix_r2_loss`,
`matrix_explained_variance_loss`, and `matrix_msle_loss` add relative-error
objectives;
`matrix_huber_loss`, `matrix_pseudo_huber_loss`, `matrix_log_cosh_loss`,
`matrix_charbonnier_loss`, and `matrix_pinball_loss` add robust matrix
objectives;
`matrix_symmetry_loss`, `matrix_diagonal_loss`,
`matrix_off_diagonal_loss`, `matrix_l1_regularization_loss`, and
`matrix_frobenius_regularization_loss` add structural objectives;
`matrix_l2_regularization_loss`, `matrix_max_regularization_loss`,
`matrix_range_regularization_loss`, `matrix_diagonal_regularization_loss`,
and `matrix_off_diagonal_regularization_loss` add matrix regularization;
`tensor_l1_loss`, `tensor_l2_loss`, `tensor_rmse_loss`, `tensor_max_error`,
and `tensor_cosine_loss` add tensor-wide objectives; `tensor_mape_loss`,
`tensor_smape_loss`, `tensor_r2_loss`, `tensor_explained_variance_loss`, and
`tensor_msle_loss` add relative-error objectives;
`tensor_l1_regularization_loss`, `tensor_l2_regularization_loss`,
`tensor_frobenius_regularization_loss`, `tensor_max_regularization_loss`, and
`tensor_range_regularization_loss` add tensor regularization;
`tensor_huber_loss`, `tensor_pseudo_huber_loss`, `tensor_log_cosh_loss`,
`tensor_charbonnier_loss`, and `tensor_pinball_loss` add robust tensor
objectives;
`vector_angle`, `vector_l1_distance`, `vector_l2_distance`,
`vector_linf_distance`, and `vector_relative_error` add vector diagnostics;
`vector_positive_count`, `vector_negative_count`, `vector_zero_count`,
`vector_nonzero_count`, and `vector_absolute_max` add vector count
diagnostics; `vector_sum`, `vector_range`, `vector_absolute_mean`,
`vector_positive_ratio`, and `vector_negative_ratio` add vector summaries;
`vector_mae`, `vector_mse`, `vector_rmse`, `vector_mape`, and `vector_smape`
measure vector prediction error; `vector_bias`, `vector_max_abs_error`,
`vector_r2_score`, `vector_explained_variance`, and `vector_msle` extend
vector error diagnostics;
`matrix_frobenius_norm`, `matrix_entrywise_mean`, `matrix_entrywise_std`,
`matrix_max_abs`, and `matrix_trace` add matrix diagnostics;
`matrix_l1_distance`, `matrix_l2_distance`, `matrix_frobenius_distance`,
`matrix_relative_error`, and `matrix_cosine_similarity` compare matrices;
`matrix_mae`, `matrix_mse`, `matrix_rmse`, `matrix_mape`, and `matrix_smape`
measure matrix prediction error; `matrix_bias`, `matrix_max_abs_error`,
`matrix_r2_score`, `matrix_explained_variance`, and `matrix_msle` extend
matrix error diagnostics;
`matrix_diagonal_mean`, `matrix_off_diagonal_mean`, `matrix_symmetry_error`,
`matrix_positive_ratio`, and `matrix_negative_ratio` add structure metrics;
`matrix_positive_count`, `matrix_negative_count`, `matrix_zero_count`,
`matrix_nonzero_count`, and `matrix_entrywise_sum` add count/sum
diagnostics; `matrix_zero_ratio`, `matrix_nonzero_ratio`, `matrix_midrange`,
`matrix_absolute_min`, and `matrix_range` add summary diagnostics;
`matrix_diagonal_std`, `matrix_diagonal_max`, `matrix_diagonal_min`,
`matrix_off_diagonal_std`, and `matrix_absolute_mean` add diagonal and
magnitude diagnostics; `matrix_diagonal_variance`, `matrix_diagonal_range`,
`matrix_off_diagonal_max`, `matrix_off_diagonal_min`, and
`matrix_off_diagonal_range` add spread diagnostics; `tensor_mean`,
`tensor_variance`, `tensor_std`, `tensor_l1_norm`, and `tensor_l2_norm` add
tensor-wide statistics; `tensor_l1_distance`, `tensor_l2_distance`,
`tensor_frobenius_distance`, `tensor_relative_error`, and
`tensor_cosine_similarity` compare tensors; `tensor_mae`, `tensor_mse`,
`tensor_rmse`, `tensor_mape`, and `tensor_smape` measure tensor prediction
error; `tensor_bias`, `tensor_max_abs_error`, `tensor_r2_score`,
`tensor_explained_variance`, and `tensor_msle` extend tensor error
diagnostics; `point_distance_mean`, `point_distance_variance`,
`point_distance_std`, `point_distance_max`, and `point_distance_min` cover
point-cloud distance statistics; `point_centroid_norm`, `point_spread`,
`point_radius_max`, `point_bbox_diagonal`, and `point_bbox_volume` add
point-cloud geometry; `point_nearest_neighbor_mean`,
`point_nearest_neighbor_min`, `point_nearest_neighbor_max`,
`point_farthest_neighbor_mean`, and `point_farthest_neighbor_min` add
neighbor-distance diagnostics; `tensor_max`, `tensor_min`,
`tensor_range`, `tensor_absolute_mean`, and `tensor_positive_ratio` summarize
tensor entries; `tensor_positive_count`, `tensor_negative_count`,
`tensor_zero_count`, `tensor_nonzero_count`, and `tensor_absolute_max`
extend tensor counting diagnostics; `tensor_negative_ratio`,
`tensor_zero_ratio`, `tensor_nonzero_ratio`, `tensor_absolute_min`, and
`tensor_midrange` add tensor summary diagnostics;
`embedding_pairwise_cosine_std_loss`, `embedding_pairwise_cosine_max_loss`,
`embedding_centroid_norm_loss`, `embedding_centroid_distance_loss`, and
`embedding_variance_loss` add embedding regularization;
`embedding_pairwise_cosine_variance_loss`,
`embedding_centroid_cosine_mean_loss`, `embedding_centroid_cosine_min_loss`,
`embedding_centroid_cosine_max_loss`, and
`embedding_centroid_cosine_std_loss` add centroid-similarity objectives;
`embedding_alignment_loss`, `embedding_uniformity_loss`,
`embedding_positive_similarity_loss`, `embedding_negative_similarity_loss`,
and `embedding_similarity_gap_loss` provide contrastive objectives;
`embedding_retrieval_infonce_loss`, `embedding_retrieval_margin_loss`,
`embedding_retrieval_triplet_loss`, `embedding_retrieval_binary_loss`, and
`embedding_retrieval_separation_loss` add retrieval objectives;
`embedding_cosine_loss`, `embedding_l2_loss`, `embedding_centroid_loss`,
`embedding_pairwise_cosine_loss`, and `embedding_cosine_margin_loss` provide
embedding objectives; `signal_l1`, `signal_l2`, `signal_rmse`, `signal_cosine_loss`,
and `signal_snr_loss` provide signal objectives; `signal_gradient_loss`,
`signal_smoothness_loss`, `signal_energy_loss`, `signal_peak_loss`, and
`signal_dynamic_range_loss` add regularization terms; `histogram_l1_loss`,
`histogram_l2_loss`, `histogram_cross_entropy_loss`, `histogram_kl_loss`, and
`histogram_jensen_shannon_loss` compare histograms;
`histogram_chi_square_loss`, `histogram_bhattacharyya_loss`,
`histogram_hellinger_loss`, `histogram_total_variation_loss`, and
`histogram_overlap_loss` add distance-based losses.
focal modulation, with optional logits and `num_classes`. Their capitalized
aliases are available.

`giou` accepts boxes shaped `[..., 4]` in `[x1, y1, x2, y2]` order. It pairs
the leading dimensions one-vs-one and returns the mean `1 - GIoU` loss. Use
`options.name`, `options.dtype`, and `options.epsilon` (default `1e-7`) to
configure the graph namespace, numeric type, and zero-area denominator guard.
`tfa.losses.giou_loss` is provided as a TensorFlow Addons-style alias.

`log_cosh` computes the numerically stable log-cosh loss
`|error| + softplus(-2|error|) - log(2)` and accepts
`options.reduction = "none" | "mean" | "sum"` (default `"mean"`, also spelled
`"sum_over_batch_size"`). `tfa.losses.LogCosh` is an alias.

`hinge(graph, labels, predictions, options)` implements binary hinge loss for
labels in `{-1, 1}`: each element is `maximum(margin - labels * predictions, 0)`.
`options.margin` defaults to `1`; reductions are `"none"`, `"mean"`, or `"sum"`
(default `"sum_over_batch_size"`, which is equivalent to `"mean"`).
`tfa.losses.Hinge` and `tfa.losses.hinge_loss` are aliases.

`kl_divergence(graph, labels, predictions, options)` follows Keras'
`kl_divergence`: both inputs are probability distributions along the last axis,
and each example contributes `sum(labels * log(labels / predictions))`. Zero
labels contribute zero, and predictions are floored by `options.epsilon`
(default `1e-7`) to keep the result finite. Reductions are `"none"`, `"mean"`,
or `"sum"` (default `"sum_over_batch_size"`). `tfa.losses.KLDivergence` and
`tfa.losses.kl_divergence_loss` are aliases.

`pinball(graph, labels, predictions, options)` implements the quantile loss
`maximum(tau * (labels - predictions), (tau - 1) * (labels - predictions))`.
`options.tau` defaults to `0.5` and must be in `[0, 1]`; reductions are
`"none"`, `"mean"` (default), or `"sum"`. `tfa.losses.PinballLoss` and
`tfa.losses.pinball_loss` are aliases.

`sigmoid_focal_crossentropy(graph, labels, predictions, options)` implements
the RetinaNet sigmoid focal loss with `options.alpha` (default `0.25`),
`options.gamma` (default `2`), `options.from_logits` (default `false`), and
`options.reduction` (`"none"` by default, matching the TensorFlow Addons
function; `"mean"` and `"sum"` are also accepted).
`tfa.losses.SigmoidFocalCrossEntropy` is an alias.

`npairs_loss(graph, labels, similarity, options)` follows
`tfa.losses.npairs_loss`: `labels` are 1-D class ids and `similarity` is the
`[batch_size, batch_size]` matrix of pairwise logits. Rows with equal labels
are normalized into a soft target distribution and the result is the mean
softmax cross entropy. `npairs_multilabel_loss` accepts binary indicator rows
instead, using the count of shared labels as the adjacency matrix.
`tfa.losses.NpairsLoss` and `tfa.losses.NpairsMultilabelLoss` are aliases.

`triplet_semihard_loss(graph, labels, embeddings, options)` implements
`tfa.losses.triplet_semihard_loss` with in-batch semi-hard negative mining.
`options.margin` defaults to `1` and `options.distance_metric` accepts `"L2"`
(default), `"squared-L2"`, or `"angular"`. `tfa.losses.TripletSemiHardLoss` is
an alias.

`lifted(graph, labels, embeddings, options)` computes the lifted structured
loss over in-batch class ids and embedding vectors, following
`tfa.losses.lifted_struct_loss`; `options.margin` defaults to `1`.
`tfa.losses.LiftedStructLoss` and `tfa.losses.lifted_struct_loss` are aliases.

`weighted_kappa(graph, labels, predictions, options)` implements
`tfa.losses.WeightedKappaLoss` for ordinal multi-class predictions. It requires
`options.num_classes`, accepts `options.weightage = "linear" | "quadratic"`
(default `"quadratic"`), and uses `options.epsilon` (default `1e-6`).
`tfa.losses.WeightedKappaLoss` is an alias.

`sparsemax(graph, logits, labels, options)` implements the Sparsemax loss from
logits, following `tfa.losses.SparsemaxLoss`. Reductions are `"none"`, `"mean"`,
or `"sum"` (default `"sum_over_batch_size"`). `tfa.losses.SparsemaxLoss`,
`tfa.losses.sparsemax_loss`, and `tfa.losses.sparsemax_loss_from_logits` are
aliases.

Loss roadmap: `focal`, `dice`, `tversky`, `triplet`, `contrastive`, `giou`,
`log_cosh`, `hinge`, `kl_divergence`, `pinball`,
`sigmoid_focal_crossentropy`, `npairs_loss`, `npairs_multilabel_loss`,
`triplet_semihard_loss`, `lifted`, `weighted_kappa`, and `sparsemax` are
available; hard-triplet mining and further specialized losses remain on the
parity roadmap.

### Metrics

- `binary_accuracy`
- `true_positives`
- `true_negatives`
- `false_positives`
- `false_negatives`
- `specificity`
- `true_positive_rate`
- `false_positive_rate`
- `false_negative_rate`
- `negative_predictive_value`
- `balanced_accuracy`
- `positive_predictive_value`
- `false_discovery_rate`
- `false_omission_rate`
- `prevalence`
- `accuracy`
- `dice_coefficient`
- `jaccard_index`
- `positive_likelihood_ratio`
- `negative_likelihood_ratio`
- `diagnostic_odds_ratio`
- `binary_crossentropy`
- `categorical_crossentropy`
- `sparse_categorical_crossentropy`
- `kullback_leibler_divergence`
- `poisson`
- `mean_squared_error`
- `mean_absolute_error`
- `mean_absolute_percentage_error`
- `root_mean_squared_error`
- `mean_squared_logarithmic_error`
- `max_error`
- `median_absolute_error`
- `explained_variance`
- `mean_poisson_deviance`
- `mean_gamma_deviance`
- `mse`
- `psnr`
- `ssim`
- `uqi`
- `ncc`
- `solarize`
- `posterize`
- `mixup`
- `cutmix`
- `erase`
- `laplacian`
- `prewitt`
- `scharr`
- `high_pass`
- `unsharp_mask`
- `rgb_to_hsl`
- `hsl_to_rgb`
- `rgb_to_lab`
- `lab_to_rgb`
- `luminance`
- `xyz_to_luv`
- `luv_to_xyz`
- `rgb_to_luv`
- `luv_to_rgb`
- `lab_to_luv`
- `mae`
- `rmse`
- `sam`
- `ergas`
- `scc`
- `zoom`
- `zoom_to_fit`
- `pad_to_square`
- `center_crop_to_size`
- `crop_to_size`
- `pad_constant`
- `pad_reflect`
- `pad_symmetric`
- `pad_to_size`
- `pad_to_aspect_ratio`
- `affine_transform`
- `perspective_transform`
- `translation_matrix`
- `rotation_matrix`
- `affine_matrix`
- `categorical_accuracy`
- `sparse_categorical_accuracy`
- `top_k_categorical_accuracy`
- `sparse_top_k_categorical_accuracy`
- `f1_score` (binary threshold or multiclass averages)
- `precision` (binary threshold or multiclass averages)
- `recall` (binary threshold or multiclass averages)
- `fbeta_score`
- `matthews_corrcoef`
- `cohen_kappa` (binary or multiclass weighted)
- `r_square`
- `pearson_correlation`
- `mean_iou`
- `multilabel_confusion_matrix`
- `hamming_loss`
- `hamming_distance`
- `auc` (binary ROC or precision-recall)
- `sensitivity_at_specificity`
- `specificity_at_sensitivity`
- `precision_at_recall`
- `recall_at_precision`
- `geometric_mean`
- `harmonic_mean`
- `multiclass_f1` (legacy macro-F1 helper)

`true_positives`, `true_negatives`, `false_positives`, and `false_negatives`
return binary confusion counts using `options.threshold` or `options.class_id`;
`specificity` returns the true-negative rate. `true_positive_rate`,
`false_positive_rate`, `false_negative_rate`, `negative_predictive_value`, and
`balanced_accuracy` expose the remaining confusion-rate metrics with the same
`threshold`/`class_id` options. `positive_predictive_value`,
`false_discovery_rate`, `false_omission_rate`, `prevalence`, and `accuracy`
complete the confusion-rate set. `dice_coefficient`, `jaccard_index`,
`positive_likelihood_ratio`, `negative_likelihood_ratio`, and
`diagnostic_odds_ratio` provide overlap and association metrics.
`binary_crossentropy`, `categorical_crossentropy`,
`sparse_categorical_crossentropy`, `kullback_leibler_divergence`, and `poisson`
expose the corresponding loss values as metrics. Their capitalized aliases are
available.

`mean_squared_error`, `mean_absolute_error`,
`mean_absolute_percentage_error`, `root_mean_squared_error`, and
`mean_squared_logarithmic_error` provide scalar regression metrics.
`max_error`, `median_absolute_error`, `explained_variance`,
`mean_poisson_deviance`, and `mean_gamma_deviance` add robust and deviance
metrics; `median_absolute_error` requires `options.input_shape`. `mse`,
`psnr`, `ssim`, `uqi`, and `ncc` expose image-quality metrics.
`concordance_correlation`, `adjusted_r_square`,
`symmetric_mean_absolute_percentage_error`,
`median_absolute_percentage_error`, and `kendall_tau` add agreement, adjusted
fit, percentage-error, and rank metrics. `multilabel_accuracy`,
`multilabel_precision`, `multilabel_recall`, `multilabel_f1`, and
`multilabel_jaccard` provide macro multilabel metrics.
`precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `average_precision`, and
`mean_reciprocal_rank` add retrieval/ranking metrics. `brier_score`,
`negative_log_likelihood`, `expected_calibration_error`,
`maximum_calibration_error`, and `calibration_curve` cover probability
calibration. `pixel_accuracy`, `mean_pixel_accuracy`, `mean_dice`,
`frequency_weighted_iou`, and `mean_specificity` add segmentation metrics.
`token_accuracy`, `sequence_accuracy`, `masked_token_accuracy`,
`balanced_token_accuracy`, and `top_k_token_accuracy` cover token
classification. `cross_entropy`, `perplexity`, and `bits_per_token` cover
language-model scoring. `edit_distance`, `word_error_rate`, and
`character_error_rate` cover sequence errors. `normalized_edit_distance`,
`sequence_error_rate`, and `accuracy_at_edit_distance` add normalized and
thresholded sequence metrics. `box_iou`, `box_accuracy_at_iou`,
`box_center_distance`, `box_corner_error`, and `box_diou` cover bounding-box
quality. `forecast_bias`, `theil_u`, `durbin_watson`,
`lag_one_autocorrelation`, and `tracking_signal` cover forecast diagnostics.
`categorical_dice`, `categorical_jaccard`, `categorical_tversky`,
`categorical_sensitivity`, and `categorical_specificity` add multiclass
segmentation metrics. `rand_index`, `pairwise_f1`, `adjusted_rand_index`,
`homogeneity`, and `completeness` add clustering metrics; `v_measure`,
`fowlkes_mallows_score`, `calinski_harabasz_index`, `davies_bouldin_index`, and
`silhouette_score` extend internal and feature-space clustering quality.
`macro_precision`, `macro_recall`, `weighted_precision`, `weighted_recall`, and
`micro_f1` add multiclass averaging metrics; `multilabel_micro_precision`,
`multilabel_micro_recall`, `multilabel_micro_f1`,
`multilabel_weighted_precision`, and `multilabel_weighted_recall` extend
multilabel averaging; `multilabel_specificity`,
`multilabel_balanced_accuracy`, `multilabel_prevalence`,
`multilabel_accuracy_per_class`, and `multilabel_false_positive_rate` add
per-class diagnostics; `multilabel_negative_predictive_value`,
`multilabel_false_discovery_rate`, `multilabel_false_omission_rate`,
`multilabel_markedness`, and `multilabel_informedness` add diagnostic ratios.
`prediction_interval_coverage`, `average_interval_width`, `interval_penalty`,
`interval_score`, and `coverage_error` evaluate prediction intervals.
`quantile_loss`, `mean_pinball_loss`, `crps`, `weighted_interval_score`, and
`quantile_calibration_error` cover probabilistic forecasts.
`demographic_parity_difference`, `equal_opportunity_difference`,
`equalized_odds_difference`, `predictive_parity_difference`, and
`disparate_impact_ratio` add fairness diagnostics; `accuracy_parity_difference`,
`false_positive_rate_difference`, `false_negative_rate_difference`,
`treatment_equality`, and `negative_predictive_value_difference` extend group
comparisons. `keypoint_distance`, `keypoint_accuracy`, `pck`,
`visible_keypoint_ratio`, and `keypoint_recall_at_threshold` cover pose
evaluation; `nme`, `keypoint_failure_rate`, `per_keypoint_error`, `oks`, and
`visible_keypoint_count` extend it. Their capitalized aliases are available.

`binary_accuracy`, `categorical_accuracy`, `sparse_categorical_accuracy`,
`top_k_categorical_accuracy`, and `sparse_top_k_categorical_accuracy` follow
Keras accuracy semantics. They accept `options.reduction` (`"mean"`, `"sum"`,
or `"none"`); the top-k variants accept `options.k` (default `5`). Their
capitalized aliases are provided.

`f1_score(graph, predictions, labels, options)` keeps the binary threshold API
by default: scalar predictions are compared with `options.threshold` (default
`0.5`). Set `options.average` to `"macro"`, `"micro"`, or `"weighted"` to use
multiclass averaging. Multiclass inputs may be integer class ids or one-hot /
score rows; `options.num_classes` sets the class count, and when it is omitted
the count is inferred from one-hot widths or the largest class id. Use
`options.predictions_one_hot` and `options.labels_one_hot` to override the
integer-versus-one-hot inference. `"weighted"` weights each class by its true
label support, while `"micro"` computes a single global F1 from all classes.

`precision`, `recall`, and `f1_score` also accept `options.class_id` to compute
the binary metric for one class selected from the last axis. Predictions and
labels should be rank-2 or higher with matching shapes; scores are compared
with `options.threshold`.

`precision(graph, predictions, labels, options)` and
`recall(graph, predictions, labels, options)` share that binary threshold and
multiclass averaging API. Binary inputs use `options.threshold` (default
`0.5`); multiclass inputs accept integer class ids or one-hot rows and
`options.average = "macro"` (default), `"micro"`, or `"weighted"`.
`tfa.metrics.Precision` and `tfa.metrics.Recall` are aliases. Both accept
`options.class_id` for one-vs-rest binary precision/recall.

`cohen_kappa(graph, predictions, labels, options)` also keeps the binary
threshold API. For multiclass kappa, pass integer class ids or one-hot rows and
set `options.num_classes` when the class count cannot be inferred. Weighted
kappa uses `options.weights = "none" | "linear" | "quadratic"` (default
`"none"`); `options.weightage` is accepted as an alias. An already-computed
confusion matrix can be passed as the `predictions` argument:

```lua
local kappa = tfa.metrics.cohen_kappa(graph, confusion_matrix,
  { weights = "quadratic" })
```

`mean_iou(graph, predictions, labels, num_classes, options)` accepts integer
class ids or one-hot rows and returns the mean intersection-over-union over
classes whose union is present in the batch. `num_classes` may also be supplied
as `options.num_classes`; pass one-hot inputs through
`options.predictions_one_hot` / `options.labels_one_hot` when inference is
ambiguous. `tfa.metrics.MeanIoU` is an alias.

`multilabel_confusion_matrix(graph, predictions, labels, num_classes, options)`
builds a `[num_classes, 2, 2]` tensor whose cells are
`[[TN, FP], [FN, TP]]` for each binary class. Inputs are binary indicator rows;
set `options.threshold` (with optional `options.from_logits`) to threshold score
rows first. `tfa.metrics.MultiLabelConfusionMatrix` is an alias.

`hamming_loss(graph, predictions, labels, options)` follows
`tfa.metrics.HammingLoss`. `options.mode` is `"multiclass"` (default) or
`"multilabel"`. With `options.threshold` set, predictions above it are active;
without a threshold the per-row maximum is selected and all-zero rows stay
inactive. `hamming_distance(graph, actuals, predictions, options)` returns the
fraction of differing element positions. `tfa.metrics.HammingLoss` is an alias.

`auc(graph, predictions, labels, options)` approximates binary ROC or
precision-recall area under the curve with a threshold sweep, following
`tf.keras.metrics.AUC`. `options.num_thresholds` defaults to `200`; set
`options.thresholds` to supply the interior thresholds instead. Use
`options.curve = "ROC"` (default) or `"PR"`, `options.summation_method =
"interpolation"` (default), `"minoring"`, or `"majoring"`, and
`options.from_logits = true` for logits. Predictions are flattened, so dense
binary and multilabel tensors are treated as one label dimension.

`sensitivity_at_specificity(graph, predictions, labels, specificity, options)`
returns the best sensitivity among thresholded operating points whose
specificity is at least the requested value. `specificity_at_sensitivity(graph,
predictions, labels, sensitivity, options)` is the symmetric metric. Both
accept `options.num_thresholds` (default `200`) and `options.from_logits`.
`tfa.metrics.SensitivityAtSpecificity` and
`tfa.metrics.SpecificityAtSensitivity` are aliases.

`precision_at_recall(graph, predictions, labels, recall, options)` returns the
best precision among operating points with recall at least the requested value;
`recall_at_precision(graph, predictions, labels, precision, options)` is the
symmetric metric. Both accept `options.num_thresholds` (default `200`) and
`options.from_logits`. `tfa.metrics.PrecisionAtRecall` and
`tfa.metrics.RecallAtPrecision` are aliases.

`geometric_mean(graph, values, options)` and
`harmonic_mean(graph, values, options)` compute the geometric and harmonic
means over all tensor elements, following `tfa.metrics.GeometricMean` and
`tfa.metrics.HarmonicMean`. `tfa.metrics.GeometricMean` and
`tfa.metrics.HarmonicMean` are aliases.

Classification metrics accept `options.name` for the graph namespace.

### Layers

- `group_normalization`
- `instance_normalization`
- `layer_normalization`
- `weight_normalization`
- `spectral_normalization`
- `filter_response_normalization`
- `rms_normalization`
- `unit_normalization`
- `standardize`
- `local_response_normalization`
- `maxout`
- `poincare_normalize`
- `tlu`
- `polynomial_crossing`
- `sparsemax`
- `adaptive_average_pooling_1d`
- `adaptive_max_pooling_1d`
- `adaptive_average_pooling_2d`
- `adaptive_max_pooling_2d`
- `adaptive_average_pooling_3d`
- `adaptive_max_pooling_3d`
- `netvlad`
- `max_unpooling_2d`
- `snake`
- `gelu`
- `spatial_pyramid_pooling_2d`
- `esn`
- `multi_head_attention`
- `noisy_dense`
- `stochastic_depth`
- `gaussian_noise`
- `gaussian_dropout`
- `dropout`
- `activity_regularization`
- `rescaling`

### Layers extras

- `poisson` (deterministic rate or noise inverse-CDF);
- `quantization` (fake-quant).

`filter_response_normalization(graph, input, options)` follows
`tfa.layers.FilterResponseNormalization` for NHWC tensors: each channel is
normalized by the root mean square over spatial axes `{ 1, 2 }`, then scaled
and shifted by per-channel `gamma` and `beta`. It requires
`options.input_shape`, accepts `options.epsilon` (default `1e-6`), and supports
`options.learned_epsilon = true` for the trainable positive epsilon term.
`tfa.layers.FilterResponseNormalization` is an alias.

`maxout(graph, input, num_units, options)` groups the selected axis
(`options.axis`, default last) into `num_units` groups and returns the group
maximum. Pass `options.input_shape` when using a non-last axis.
`tfa.layers.Maxout` is an alias.

`poincare_normalize(graph, input, options)` follows
`tfa.layers.PoincareNormalize`: each slice along `options.axis` (default `1`)
is projected into the Poincare ball with norm at most `1 - epsilon`
(`options.epsilon`, default `1e-5`). Slices already inside the ball are
unchanged. The result table exposes `output`, `axis`, and `epsilon`.
`tfa.layers.PoincareNormalize` is an alias.

`tlu(graph, input, options)` follows `tfa.layers.TLU`: each non-batch
coordinate has a learnable threshold `tau`, and `options.affine = true` adds a
learnable slope `alpha` to the threshold. Use `options.tau`/`options.alpha` for
custom initial values. The result exposes `output`, `tau`, `alpha`, `variables`,
and `initializers`. `tfa.layers.TLU` is an alias.

`polynomial_crossing(graph, x0, x, options)` follows
`tfa.layers.PolynomialCrossing`, returning
`x0 * (W x + diag_scale * x) + bias + x`. Set `options.projection_dim` for a
low-rank factorization, `options.diag_scale`, and `options.use_bias`. The
result exposes `output`, the kernel variables, `bias`, `variables`, and
`initializers`. `tfa.layers.PolynomialCrossing` is an alias.

`sparsemax(graph, input, options)` follows `tfa.layers.Sparsemax`, projecting
logits onto the probability simplex along `options.axis` (default last). The
result exposes `output` and the resolved `axis`. `tfa.layers.Sparsemax` is an
alias.

`adaptive_average_pooling_2d(graph, input, output_size, options)` and
`adaptive_max_pooling_2d(graph, input, output_size, options)` follow TensorFlow
Addons' adaptive 2D pooling layers. They accept int or `{rows, cols}` output
sizes and `options.data_format = "channels_last"` (default) or
`"channels_first"`. Input height and width must be divisible by the requested
bins. `tfa.layers.AdaptiveAveragePooling2D` and
`tfa.layers.AdaptiveMaxPooling2D` are aliases.

`adaptive_average_pooling_1d(graph, input, output_size, options)` and
`adaptive_max_pooling_1d(graph, input, output_size, options)` provide the
corresponding rank-3 adaptive 1D pooling layers. Input length must be divisible
by `output_size`; `options.data_format` supports channels-last and
channels-first. `tfa.layers.AdaptiveAveragePooling1D` and
`tfa.layers.AdaptiveMaxPooling1D` are aliases.

`adaptive_average_pooling_3d(graph, input, output_size, options)` and
`adaptive_max_pooling_3d(graph, input, output_size, options)` provide rank-5
adaptive 3D pooling. Spatial dimensions must be divisible by the requested
`{depth, rows, cols}` bins. `tfa.layers.AdaptiveAveragePooling3D` and
`tfa.layers.AdaptiveMaxPooling3D` are aliases.

`netvlad(graph, input, num_clusters, options)` follows `tfa.layers.NetVLAD`,
aggregating `[batch, time, feature]` frames into a normalized
`[batch, feature * clusters]` descriptor. It requires `options.input_shape` and
returns the kernel, bias, and cluster-center variables.

`max_unpooling_2d(graph, updates, mask, options)` follows
`tfa.layers.MaxUnpooling2D`, scattering pooled values back to their argmax
positions. It accepts `options.pool_size`, `options.strides`, and
`options.padding = "SAME" | "VALID"`.

`snake(graph, input, options)` is the trainable-frequency Snake layer wrapper;
it accepts `options.frequency` as the initial positive frequency and returns the
frequency variable with the output. `tfa.layers.Snake` is an alias.

`gelu(graph, input, options)` exposes the tanh-approximation GELU activation as
a layer. `tfa.layers.GELU` is an alias.

`spatial_pyramid_pooling_2d(graph, input, bins, options)` follows
`tfa.layers.SpatialPyramidPooling2D`, cropping each bin to divisible spatial
dimensions, applying adaptive average pooling, flattening the bins, and
concatenating them along the bin axis. It supports channels-last and
channels-first inputs. `tfa.layers.SpatialPyramidPooling2D` is an alias.

`esn(graph, input, units, options)` follows `tfa.layers.ESN` for a fixed
reservoir over statically-sized `[batch, time, feature]` inputs. The recurrent
matrix is connectivity-masked and scaled by its Frobenius norm, an upper bound
on the spectral radius. Options include `connectivity`, `leaky`,
`spectral_radius`, `use_bias`, `activation = "tanh" | "linear"`, and
`return_sequences`. `tfa.layers.ESN` is an alias.

`multi_head_attention(graph, query, key, value, options)` implements scaled
dot-product multi-head attention for rank-3 tensors. It accepts
`query_shape`/`key_shape`/`value_shape`, `num_heads`, `key_dim`, `value_dim`,
and `use_bias`, returning the output, attention scores, variables, and
initializers. `tfa.layers.MultiHeadAttention` is an alias.

`rms_normalization`, `unit_normalization`, and `standardize` provide last-axis
(or `options.axis`) normalization variants. `local_response_normalization`
wraps TensorFlow's LRN op with configurable `depth_radius`, `bias`, `alpha`,
and `beta`. Their capitalized aliases are available.

`gaussian_noise`, `gaussian_dropout`, and `dropout` implement the corresponding
Keras regularization layers; set `options.training = false` for inference
identity. `activity_regularization` returns `output` and
`regularization_loss`, while `rescaling` applies `options.scale` and
`options.offset`. Their capitalized aliases are available.

`max_pool2d` and `avg_pool2d` expose 2D pooling with configurable
`pool_size`, `strides`, `padding`, and `data_format`.
`global_avg_pool2d`/`global_max_pool2d` reduce spatial axes, and `flatten`
requires `options.input_shape`. `permute`, `repeat_vector`, `reshape`,
`up_sampling2d`, and `zero_padding2d` provide shape-manipulation layers; all
except `up_sampling2d`/`zero_padding2d` use one-based non-batch axes or target
shapes. `add`, `subtract`, `multiply`, `average`, and `concatenate` implement
Keras-style merge layers over tensor lists. `spatial_dropout` and its 1D/2D/3D
wrappers drop whole feature maps; `alpha_dropout` implements SELU-compatible
dropout. `center_crop`, `random_crop`, `random_flip`, `resizing`, and
`random_rotation` expose image preprocessing layers over the image helpers;
`random_brightness`, `random_contrast`, `random_saturation`, and `random_hue`
add photometric wrappers; `random_translation`, `random_shear`, `random_gamma`,
`random_invert`, and `random_solarize` cover geometric/photometric
augmentation, and `crf` builds a trainable linear-chain CRF over the text
helpers. `max_pool1d`/`avg_pool1d` and `max_pool3d`/`avg_pool3d` add temporal
and volumetric pooling, with `global_avg_pool3d` reducing all spatial axes.
`cropping1d`/`cropping2d`/`cropping3d` trim borders, while
`zero_padding1d`/`zero_padding3d` pad them. `global_avg_pool1d`,
`global_max_pool1d`, and `global_max_pool3d` reduce spatial axes, while
`global_avg_pool`/`global_max_pool` select axes from the input rank. `dense`
and `embedding` expose trainable projection/lookup layers, `activation` and
`softmax` apply elementwise functions, `batch_normalization` supports batch
and inference statistics, and `conv1d`/`conv2d`/`depthwise_conv2d`/
`separable_conv2d`/`conv2d_transpose` provide trainable convolutions.
`conv3d`, `conv1d_transpose`, and `conv3d_transpose` extend them to volumes and
transposed 1D/3D shapes; `up_sampling1d` and `up_sampling3d` repeat sequence
and volume elements. `scaled_dot_product_attention`, `dot_product_attention`,
`additive_attention`, and `attention` provide attention scoring, while
`causal_mask` builds autoregressive masks. `sinusoidal_positional_encoding`,
`learned_positional_embedding`, and `positional_encoding` add position
signals; `padding_mask` and `relative_position_bias` support masked attention.
`feed_forward`/`position_wise_feed_forward`, `transformer_encoder_block`, and
`transformer_encoder` compose transformer blocks, while
`token_position_embedding` combines token lookup with positions.
`masked_multi_head_attention`/`cross_attention`, `transformer_decoder_block`,
`transformer_decoder`, and `transformer` add masked and encoder-decoder
attention stacks. `rnn_cell`, `lstm_cell`, and `gru_cell` expose single-step
recurrent cells; `simple_rnn`, `lstm`, and `gru` unroll them over static
sequences. `rnn` dispatches by cell type, `bidirectional_simple_rnn`/
`bidirectional_lstm` concatenate both directions, and `deep_rnn` stacks
recurrent layers. `sequence_mask`/`masking` build masks, and
`masked_softmax`/`masked_mean`/`masked_max` apply them over time. Their
capitalized aliases are available.

`noisy_dense(graph, input, units, options)` follows `tfa.layers.NoisyDense`:
it learns mean and sigma kernel/bias variables and multiplies the sigma terms
by factorised Gaussian noise (or independent noise with
`options.use_factorised = false`). It requires `options.input_shape`, accepts
`options.sigma`, `options.use_bias`, `options.activation`, and
`options.seed`/`options.seed2`; pass `options.remove_noise = true` for the
noise-free mean layer. `options.noise_kernel` and `options.noise_bias` inject
explicit noise tensors. The result table exposes `output`, the mean/sigma
variables, `variables`, and `initializers`. `tfa.layers.NoisyDense` is an
alias.

`stochastic_depth(graph, shortcut, residual, options)` follows TensorFlow
Addons' `[shortcut, residual]` contract. With `options.training = false` it
returns `shortcut + survival_probability * residual`; in training mode it keeps
the whole residual branch with probability `options.survival_probability`
(default `0.5`) and uses `options.seed` / `options.seed2` for the Bernoulli
draw. `options.training` may also be a boolean graph tensor.
`tfa.layers.StochasticDepth` is an alias.

### Optimizers

- `LAMB`
- `NovoGrad`
- `LazyAdam`
- `Yogi`
- `AdamW`
- `SGDW`
- `RectifiedAdam`
- `Adam`
- `Nadam`
- `Adagrad`
- `Adadelta`
- `Momentum`
- `CenteredRMSprop`
- `ProximalAdagrad`
- `Ftrl`
- `AMSGrad`
- `Lion`
- `Adamax`
- `RMSprop`
- `ConditionalGradient` (Frobenius or nuclear norm)
- `MovingAverage` (wrapper)
- `Lookahead` (wrapper)
- `WeightDecay` (wrapper)
- `clip_by_norm`
- `clip_by_global_norm`
- `exponential_moving_average`
- `gradient_accumulation`
- `apply_gradients`
- `exponential_decay`
- `cosine_decay`
- `polynomial_decay`
- `inverse_time_decay`
- `piecewise_constant`

`LazyAdam(graph, loss, variables, options)` follows TensorFlow Addons'
sparse-friendly Adam semantics: moment accumulators and variables are only
updated where the gradient is non-zero, while the beta-power schedule advances
on every step. It accepts the same learning-rate, beta, epsilon, and
weight-decay options as `LAMB`.

`ConditionalGradient(graph, loss, variables, options)` applies the
conditional-gradient update
`learning_rate * variable - (1 - learning_rate) * lambda * direction`.
For `ord = "fro"`, `direction = gradient / (||gradient|| + epsilon)`; for
`ord = "nuclear"`, it uses the top singular vector. It accepts
`options.learning_rate`, `options.lambda_` (or `options.lambda`),
`options.epsilon`, and `options.gradients`.

`Yogi(graph, loss, variables, options)` follows `tfa.optimizers.Yogi` with the
sign-based second-moment accumulator. It accepts `options.learning_rate`,
`options.beta1`, `options.beta2`, `options.epsilon`,
`options.initial_accumulator_value`, `options.activation = "sign" | "tanh"`,
and optional `options.l1_regularization_strength` /
`options.l2_regularization_strength` proximal terms.

`AdamW(graph, loss, variables, options)` exposes the core decoupled AdamW
update with TensorFlow Addons' default `weight_decay` of `0.004`.
`SGDW(graph, loss, variables, options)` exposes SGD with decoupled weight
decay and optional `momentum`/`nesterov`.

`RectifiedAdam(graph, loss, variables, options)` implements variance-rectified
Adam with configurable betas, epsilon, weight decay, and
`options.sma_threshold`. `Adam`, `Nadam`, `Adagrad`, `Adadelta`, `Momentum`,
`CenteredRMSprop`, `ProximalAdagrad`, `Ftrl`, `AMSGrad`, `Lion`, `Adamax`, and
`RMSprop` wrap the core optimizers with TensorFlow-compatible options.
`clip_by_norm`/`clip_by_global_norm`, `exponential_moving_average`,
`gradient_accumulation`, and `apply_gradients` expose the corresponding core
training utilities. `exponential_decay`, `cosine_decay`, `polynomial_decay`,
`inverse_time_decay`, and `piecewise_constant` provide graph learning-rate
schedules.

`MovingAverage(base_optimizer, options)` wraps a core optimizer and maintains a
shadow moving average of every variable with `options.average_decay` (default
`0.99`). `options.start_step`, `options.dynamic_decay`, and
`options.num_updates` follow TensorFlow Addons. The returned state includes
`average_variables` and `assign_averages`, a list of targets that copies the
averages back into the fast variables.

`Lookahead(base_optimizer, options)` wraps a core optimizer function such as
`tfa.optimizers.LAMB` or `tfa.optimizers.NovoGrad`. It keeps a slow copy of
every variable and updates the fast weights through the base optimizer. Every
`sync_period` steps (default `5`) the fast weights are blended toward the slow
weights by `slow_step_size` (default `0.5`) and both copies are synchronized.

```lua
local lookahead = tfa.optimizers.Lookahead(tfa.optimizers.LAMB,
  { sync_period = 5, slow_step_size = 0.5, learning_rate = 0.01 })
local targets, gradients, state = lookahead(graph, loss, { weight })
session:run({}, {}, { weight.initializer, unpack(state.initializers) })
session:run(feeds, {}, targets)
```

Options other than `sync_period`, `slow_step_size`, `name`, and `base_name` are
forwarded to the base optimizer; call-time options override construction-time
options. The returned state includes the usual `initializers` and `variables`,
plus `slow_weights` (parallel to the variable list), `step`, `base_state`, and
the resolved `sync_period`/`slow_step_size`.

### Image

- `flip_left_right`
- `flip_up_down`
- `adjust_brightness`
- `adjust_saturation`
- `adjust_hue`
- `adjust_hsv_in_yiq`
- `adjust_gamma`
- `adjust_contrast`
- `random_brightness`
- `random_contrast`
- `random_saturation`
- `random_hue`
- `random_crop`
- `rgb_to_hsv`
- `hsv_to_rgb`
- `rgb_to_grayscale`
- `grayscale_to_rgb`
- `rgb_to_yuv`
- `yuv_to_rgb`
- `rgb_to_yiq`
- `yiq_to_rgb`
- `equalize`
- `transform`
- `compose_transforms`
- `angles_to_projective_transforms`
- `translations_to_projective_transforms`
- `flat_transforms_to_matrices`
- `matrices_to_flat_transforms`
- `shear_x`
- `shear_y`
- `cutout`
- `random_cutout`
- `resize_nearest`
- `bilinear_resize`
- `area_resize`
- `resize_bicubic`
- `crop_and_resize`
- `pad_to_bounding_box`
- `crop_to_bounding_box`
- `resize_with_pad`
- `central_crop`
- `dense_image_warp`
- `sharpness`
- `blend`
- `gaussian_filter2d`
- `median_filter2d`
- `mean_filter2d`
- `sobel_edges`
- `translate`
- `rotate`
- `random_hsv_in_yiq`
- `random_flip_left_right`
- `random_flip_up_down`
- `random_rotate`
- `random_translate`
- `random_shear`
- `random_gamma`
- `random_invert`
- `random_solarize`
- `random_posterize`
- `random_equalize`
- `box_blur`
- `sharpen`
- `emboss`
- `edge_detect`
- `motion_blur`
- `dilate2d`
- `erode2d`
- `morphological_gradient`
- `threshold`
- `invert`
- `transpose_image`
- `rotate90`
- `rotate180`
- `rotate270`
- `random_rotate90`
- `rgb_to_ycbcr`
- `ycbcr_to_rgb`
- `rgb_to_ypbpr`
- `rgb_to_xyz`
- `xyz_to_rgb`
- `add_gaussian_noise`
- `salt_and_pepper_noise`
- `speckle_noise`
- `poisson_noise`
- `contrast_stretch`
- `mse`
- `psnr`
- `ssim`
- `uqi`
- `ncc`
- `solarize`
- `posterize`
- `mixup`
- `cutmix`
- `erase`
- `laplacian`
- `prewitt`
- `scharr`
- `high_pass`
- `unsharp_mask`
- `rgb_to_hsl`
- `hsl_to_rgb`
- `rgb_to_lab`
- `lab_to_rgb`
- `luminance`
- `xyz_to_luv`
- `luv_to_xyz`
- `rgb_to_luv`
- `luv_to_rgb`
- `lab_to_luv`
- `mae`
- `rmse`
- `sam`
- `ergas`
- `scc`
- `zoom`
- `zoom_to_fit`
- `pad_to_square`
- `center_crop_to_size`
- `crop_to_size`
- `pad_constant`
- `pad_reflect`
- `pad_symmetric`
- `pad_to_size`
- `pad_to_aspect_ratio`
- `affine_transform`
- `perspective_transform`
- `translation_matrix`
- `rotation_matrix`
- `affine_matrix`

`adjust_saturation(graph, image, saturation, name)` scales HSV saturation,
following `tf.image.adjust_saturation`: `0` produces grayscale and `1`
preserves the image. `tfa.image.AdjustSaturation` is an alias.

`adjust_hue(graph, image, delta, name)` rotates hue by a normalized delta,
following `tf.image.adjust_hue`. `tfa.image.AdjustHue` is an alias.

`adjust_hsv_in_yiq(graph, image, delta_hue, scale_saturation, scale_value,
options)` follows `tfa.image.adjust_hsv_in_yiq`, applying hue rotation in radians
and saturation/value scaling in YIQ color space.
`tfa.image.AdjustHSVInYIQ` is an alias.

`adjust_gamma(graph, image, gamma, gain, name)` follows `tf.image.adjust_gamma`
with `gain * input^gamma`. `adjust_contrast(graph, image, contrast, name)`
follows `tf.image.adjust_contrast`, scaling each channel around its spatial
mean. `tfa.image.AdjustGamma` and `tfa.image.AdjustContrast` are aliases.

`random_brightness`, `random_contrast`, `random_saturation`, and `random_hue`
sample a single augmentation factor per call using `options.seed` /
`options.seed2`, matching TensorFlow's random color helpers. `random_crop`
returns a random contiguous `{height, width}` crop shared by the batch.

`rgb_to_hsv` and `hsv_to_rgb` convert rank-3+ RGB/HSV tensors.
`rgb_to_grayscale` uses the standard 0.2989/0.587/0.114 luminance weights and
`grayscale_to_rgb` replicates the grayscale channel. `rgb_to_yuv`/`yuv_to_rgb`
and `rgb_to_yiq`/`yiq_to_rgb` apply the corresponding color-space matrices.
Their capitalized aliases are provided for consistency.

`random_flip_left_right`, `random_flip_up_down`, `random_rotate`,
`random_translate`, and `random_shear` add seeded random geometric
augmentation. Set `options.training = false` for the flip layers; the affine
helpers require `options.input_shape` and accept interpolation/fill options.
Their capitalized aliases are available.

`random_gamma`, `random_invert`, `random_solarize`, `random_posterize`, and
`random_equalize` provide seeded photometric augmentation. Probabilities use
`options.probability`; `random_equalize` requires `options.input_shape`. Their
capitalized aliases are available.

`box_blur`, `sharpen`, `emboss`, `edge_detect`, and `motion_blur` apply
per-channel 2D convolution kernels to static rank-4 NHWC images.
`dilate2d`, `erode2d`, and `morphological_gradient` expose square morphology;
`threshold` binarizes values and `invert` mirrors normalized images.
`transpose_image`, `rotate90`, `rotate180`, and `rotate270` perform exact
quarter-turn geometry, while `random_rotate90` supports random or fixed `k`
turns. `rgb_to_ycbcr`/`ycbcr_to_rgb`, `rgb_to_ypbpr`, and
`rgb_to_xyz`/`xyz_to_rgb` provide additional color-space conversions.
`add_gaussian_noise`, `salt_and_pepper_noise`, `speckle_noise`, and
`poisson_noise` provide noise augmentation; `contrast_stretch` rescales each
image to `[0, 1]`. `mse`, `psnr`, `ssim`, `uqi`, and `ncc` expose image
quality metrics. `solarize`/`posterize` provide deterministic photometric
transforms, and `mixup`/`cutmix`/`erase` implement image mixing and region
erasing. `laplacian`, `prewitt`, and `scharr` provide edge filters, while
`high_pass` and `unsharp_mask` sharpen frequency content. `rgb_to_hsl`,
`hsl_to_rgb`, `rgb_to_lab`, `lab_to_rgb`, and `luminance` add HSL/LAB color
conversions and luminance. `xyz_to_luv`, `luv_to_xyz`, `rgb_to_luv`,
`luv_to_rgb`, and `lab_to_luv` add CIELUV conversions. `mae`, `rmse`, `sam`,
`ergas`, and `scc` add remote-sensing/image similarity metrics. `zoom`,
`zoom_to_fit`, `pad_to_square`, `center_crop_to_size`, and `crop_to_size`
cover resize/crop composition. `pad_constant`, `pad_reflect`, `pad_symmetric`,
`pad_to_size`, and `pad_to_aspect_ratio` cover padding modes.
`affine_transform`/`perspective_transform` apply projective matrices, while
`translation_matrix`, `rotation_matrix`, and `affine_matrix` build them. Their
capitalized aliases are available.

`equalize(graph, image, options)` performs per-channel histogram equalization
for static rank-3 HWC or rank-4 NHWC images, following `tfa.image.equalize`.
`options.bins` defaults to `256`; `options.input_shape` is required.
`tfa.image.Equalize` is an alias.

`transform(graph, image, transforms, options)` follows `tfa.image.transform`.
Each transform row is `[a0, a1, a2, b0, b1, b2, c0, c1]` and maps output
coordinates back into the input. It accepts `options.output_shape`,
`options.interpolation`, `options.fill_mode`, and `options.fill_value`, and
supports rank-2 HW, rank-3 HWC, and rank-4 NHWC images.
`tfa.image.Transform` is an alias.

`compose_transforms(graph, transforms, options)` follows
`tfa.image.compose_transforms`, multiplying a non-empty list of flat eight-value
transform vectors or transform-row matrices into one composed transform.
`tfa.image.ComposeTransforms` is an alias.

`angles_to_projective_transforms(graph, angles, image_height, image_width,
options)` follows `tfa.image.angles_to_projective_transforms`, converting one
angle or a list of angles in radians into flat projective transform rows.
`tfa.image.AnglesToProjectiveTransforms` is an alias.

`translations_to_projective_transforms(graph, translations, options)` converts
one `{dx, dy}` pair or a list of pairs into flat transform rows.
`flat_transforms_to_matrices` appends the homogeneous coordinate, and
`matrices_to_flat_transforms` normalizes by the homogeneous entry. Their
capitalized aliases are available.

`shear_x(graph, image, level, options)` and `shear_y(graph, image, level,
options)` apply horizontal or vertical shear through the projective transform
op, honoring `options.interpolation`, `options.fill_mode`, and
`options.replace`. `tfa.image.ShearX` and `tfa.image.ShearY` are aliases.

`cutout(graph, images, mask_size, offset, options)` follows `tfa.image.cutout`
for rank-4 NHWC images. `mask_size` is a positive even `{height, width}` pair;
`offset` is a center pair shared by the batch or one pair per image.
`options.constant_values` controls the fill. `tfa.image.Cutout` is an alias.

`random_cutout(graph, images, mask_size, options)` follows
`tfa.image.random_cutout`, sampling a per-image center using
`options.seed`/`options.seed2`. `tfa.image.RandomCutout` is an alias.

`bilinear_resize(graph, image, height, width, name, options)` resizes rank-4
NHWC images with bilinear interpolation. By default it uses half-pixel centers,
matching `tf.image.resize(..., method = "bilinear")`; pass
`options.half_pixel_centers = false` or `options.align_corners = true` to
change the sampling convention. `area_resize(graph, image, height, width, name,
options)` uses area interpolation and averages the source pixels covered by
each destination pixel for float32/float64 images.
`tfa.image.BilinearResize` and `tfa.image.AreaResize` are aliases.

`sharpness(graph, image, factor, name, options)` follows `tfa.image.sharpness`
using PIL's 3x3 smoothing kernel. `factor = 1` preserves the image, lower
values blend toward the smoothed interior while retaining the original border,
and values above 1 extrapolate. It supports rank-3 HWC and rank-4 NHWC images
(`options.rank` for rank-3 inputs). `tfa.image.Sharpness` is an alias.

`dense_image_warp(graph, image, flow, options)` follows
`tfa.image.dense_image_warp`, sampling the source image at
`[row - flow_y, column - flow_x]` with bilinear interpolation and
nearest-border handling. `flow` has shape `[batch, height, width, 2]`.
`tfa.image.DenseImageWarp` is an alias.

`resize_bicubic(graph, image, height, width, name, options)` resizes rank-4
images with bicubic interpolation. `crop_and_resize(graph, image, boxes,
box_ind, crop_size, options)` samples normalized boxes with bilinear or nearest
interpolation. Their capitalized aliases are available.

`pad_to_bounding_box` and `crop_to_bounding_box` place or extract a static
rank-4 image rectangle. `resize_with_pad` preserves aspect ratio with bilinear
resize and centered padding, while `central_crop` extracts a centered fraction.
These helpers require `options.input_shape`. Their capitalized aliases are
available.

`blend(graph, image1, image2, factor, name)` follows `tfa.image.blend`:
factors between 0 and 1 interpolate and round, while factors above 1
extrapolate and clip to `0..255`. `tfa.image.Blend` is an alias.

`gaussian_filter2d(graph, image, options)` blurs rank-4 NHWC images (or rank-3
HWC images with `options.rank = 3`) using an odd-sized Gaussian kernel. It
accepts `filter_shape` (default `{ 3, 3 }`), `sigma` (number or
`{ sigma_y, sigma_x }`), and `padding` (`"REFLECT"` by default, plus
`"SYMMETRIC"`, `"CONSTANT"`, `"SAME"`, and `"VALID"`).

`median_filter2d(graph, image, options)` applies a median filter to rank-2,
rank-3, or rank-4 images (`options.rank`, default `4`). It accepts `filter_shape`
(default `{ 3, 3 }`, odd or even), `padding` (`"REFLECT"` by default, plus
`"SYMMETRIC"` and `"CONSTANT"`), and `constant_values` for constant padding.

`mean_filter2d(graph, image, options)` applies an average filter to rank-2,
rank-3, or rank-4 images (`options.rank`, default `4`). It accepts `filter_shape`
(default `{ 3, 3 }`, odd or even), `padding` (`"REFLECT"` by default, plus
`"SYMMETRIC"` and `"CONSTANT"`), and `constant_values` for constant padding.
Integer images are computed in float32 and cast back to their source type.

`sobel_edges(graph, image, options)` follows `tf.image.sobel_edges` for rank-4
NHWC `float32` or `float64` images. It reflect-pads the image by one pixel and
applies the vertical and horizontal Sobel filters per channel, returning a
tensor shaped `[batch, height, width, channels, 2]` whose final axis is
`[dy, dx]`.

`translate(graph, image, translations, options)` follows `tfa.image.translate`
for rank-2 HW, rank-3 HWC, or rank-4 NHWC images (pass `options.rank` for rank-3
or rank-2 inputs). A single `{ dx, dy }` pair applies to the whole input, or a
list of pairs supplies one translation per batch image. `options.interpolation`
is `"nearest"` (default) or `"bilinear"`; `options.fill_mode` is `"constant"`
(default), `"reflect"`, `"wrap"`, or `"nearest"`; and `options.fill_value` sets
the constant fill. `tfa.image.Translate` is an alias.

`rotate(graph, image, angles, options)` rotates rank-2 HW, rank-3 HWC, or
rank-4 NHWC images counterclockwise by radians (`options.rank` is required for
rank-3/rank-2 inputs). A scalar angle applies to the whole input, or a list
supplies one angle per batch image. It accepts the same `interpolation`,
`fill_mode`, and `fill_value` options as `translate`.
`tfa.image.Rotate` is an alias.

`random_hsv_in_yiq(graph, image, options)` follows
`tfa.image.random_hsv_in_yiq` for rank-3 or rank-4 float RGB images. It samples
a hue delta in `[-max_delta_hue, max_delta_hue]` radians and saturation/value
scales from `lower_saturation`/`upper_saturation` and
`lower_value`/`upper_value` (all default to `1`, with `max_delta_hue` default
`0`), using `options.seed`/`options.seed2` for reproducibility.
`tfa.image.RandomHSVInYIQ` is an alias.

### Callbacks

- `TimeStopping`
- `TerminateOnNaN`
- `BackupAndRestore`
- `CSVLogger`
- `TQDMProgressBar` (plain Lua progress output)
- `EarlyStopping`
- `History`
- `ModelCheckpoint`
- `LambdaCallback`
- `ProgbarLogger`
- `LearningRateScheduler`
- `ReduceLROnPlateau`
- `TensorBoard`
- `WarmupScheduler`
- `CosineAnnealingScheduler`

`TQDMProgressBar(options)` provides a dependency-free progress callback with
train/epoch lifecycle hooks, metric formatting, and optional progress output.
It never imports Python or an external tqdm package.

### Text / CRF

- `crf_unary_score`
- `crf_binary_score`
- `crf_sequence_score`
- `crf_log_likelihood`
- `crf_decode`
- `crf_log_norm`
- `crf_constrained_decode`
- `sequence_mask`
- `reverse_sequence`
- `pad_sequences`
- `ctc_greedy_decode`
- `ctc_beam_search_decode`
- `ctc_decode`

The CRF helpers operate on static `[batch, time, tags]` inputs, integer tag
paths, sequence lengths, and a `[tags, tags]` transition matrix.
`crf_decode` returns the best path and its score; `crf_constrained_decode`
applies an allowed-transition mask, and `crf_log_norm` returns the log
partition. `sequence_mask`, `reverse_sequence`, and `pad_sequences` provide
sequence utilities.

`EarlyStopping(options)` monitors `options.monitor` (default `"loss"`) with
`patience` and `min_delta`. `History` records epoch metric series,
`ModelCheckpoint` saves improving models through `model:save_training(path)`
with `{epoch}`/`{monitor}` placeholders, `LambdaCallback` delegates hooks to
Lua functions, and `ProgbarLogger` prints dependency-free batch progress.
`LearningRateScheduler`, `ReduceLROnPlateau`, `WarmupScheduler`, and
`CosineAnnealingScheduler` adapt learning rates during training, while
`TensorBoard` writes metric CSVs.

## Parity status

| Area | Implemented | Remaining TensorFlow Addons work |
| --- | --- | --- |
| Activations | `gelu`, `swish`, `mish`, `lisht`, `tanhshrink`, `snake`, `hard_sigmoid`, `softsign`, `softplus`, `elu`, `selu`, `relu6`, `leaky_relu`, `exponential`, `softmax`, `log_softmax`, `relu`, `sigmoid`, `tanh`, `linear`, `hard_swish` | additional activation wrappers |
| Regularizers | `l1`, `l2`, `l1_l2`, `orthogonal`, `total_variation`, `elastic_net`, `group_lasso`, `unit_norm_penalty`, `max_norm_penalty`, `smoothness` | further weight penalties |
| Initializers | `zeros`, `ones`, `constant`, `random_normal`, `truncated_normal`, `glorot_uniform`, `glorot_normal`, `he_uniform`, `he_normal`, `lecun_uniform`, `lecun_normal`, `random_uniform`, `identity`, `orthogonal`, `variance_scaling` | further initializer distributions |
| Constraints | `max_norm`, `unit_norm`, `non_neg`, `min_max_norm`, `radial`, `min_norm`, `max_abs`, `non_pos`, `clip`, `project_l2_ball` | further weight constraints |
| Losses | `focal`, `dice`, `tversky`, `triplet`, `contrastive`, `giou`, `log_cosh`, `hinge`, `kl_divergence`, `pinball`, `sigmoid_focal_crossentropy`, `npairs_loss`, `npairs_multilabel_loss`, `triplet_semihard_loss`, `lifted`, `weighted_kappa`, `sparsemax`, `mean_squared_error`, `mean_absolute_error`, `mean_absolute_percentage_error`, `mean_squared_logarithmic_error`, `binary_crossentropy`, `categorical_crossentropy`, `sparse_categorical_crossentropy`, `poisson`, `cosine_similarity`, `categorical_hinge`, `squared_hinge`, `huber`, `log_loss`, `categorical_focal_crossentropy`, `sparse_categorical_focal_crossentropy`, `gaussian_nll`, `laplace_nll`, `cauchy_nll`, `tweedie`, `gamma`, `charbonnier`, `ssim`, `psnr`, `total_variation`, `gradient_difference`, `iou`, `alpha_iou`, `diou`, `ciou`, `eiou`, `jaccard`, `focal_tversky`, `sensitivity`, `specificity`, `balanced_crossentropy`, `label_smoothed_crossentropy`, `sparse_label_smoothed_crossentropy`, `tukey_biweight`, `andrews_wave`, `fair`, `cauchy`, `geman_mcclure`, `ctc`, `distillation`, `soft_target_crossentropy`, `feature_distillation`, `attention_transfer`, `relational_distillation`, `categorical_dice`, `categorical_jaccard`, `categorical_tversky`, `categorical_focal_tversky`, `categorical_sensitivity`, `bpr`, `hinge_rank`, `ranknet`, `listwise_softmax`, `soft_ndcg`, `nt_xent`, `barlow_twins`, `vicreg_invariance`, `vicreg_variance`, `vicreg_covariance`, `ordinal_binary`, `ordinal_mse`, `coral`, `earth_mover`, `ordinal_ce`, `cosface`, `arcface`, `sphereface`, `angular_softmax`, `center`, `bce_with_logits`, `class_balanced_bce`, `asymmetric_focal`, `multilabel_soft_margin`, `focal_bce`, `balanced_softmax`, `class_balanced_focal`, `weighted_binary_crossentropy`, `weighted_categorical_crossentropy`, `weighted_sparse_categorical_crossentropy`, `symmetric_crossentropy`, `generalized_crossentropy`, `taylor_crossentropy`, `normalized_crossentropy`, `bi_tempered`, `keypoint_l1`, `keypoint_l2`, `keypoint_distance_loss`, `wing_loss`, `oks_loss`, `keypoint_huber`, `keypoint_log_cosh`, `keypoint_pseudo_huber`, `keypoint_charbonnier`, `keypoint_geman_mcclure`, `gram_matrix`, `content_loss`, `style_loss`, `style_transfer_loss`, `color_loss`, `adversarial_loss`, `generator_loss`, `discriminator_loss`, `wasserstein_loss`, `hinge_gan_loss`, `least_squares_generator_loss`, `least_squares_discriminator_loss`, `relativistic_generator_loss`, `relativistic_discriminator_loss`, `boundary_equilibrium_loss`, `feature_matching_loss`, `dragan_loss`, `wasserstein_generator_loss`, `wasserstein_discriminator_loss`, `non_saturating_generator_loss`, `cycle_consistency_loss`, `identity_loss`, `perceptual_loss`, `feature_consistency_loss`, `cycle_gan_loss`, `depth_l1`, `depth_l2`, `berhu`, `silog`, `scale_invariant_loss` | hard triplet and further specialized losses |
| Metrics | `true_positives`, `true_negatives`, `false_positives`, and `false_negatives`
return binary confusion counts using `options.threshold` or `options.class_id`;
`specificity` returns the true-negative rate. `true_positive_rate`,
`false_positive_rate`, `false_negative_rate`, `negative_predictive_value`, and
`balanced_accuracy` expose the remaining confusion-rate metrics with the same
`threshold`/`class_id` options. `positive_predictive_value`,
`false_discovery_rate`, `false_omission_rate`, `prevalence`, and `accuracy`
complete the confusion-rate set. `dice_coefficient`, `jaccard_index`,
`positive_likelihood_ratio`, `negative_likelihood_ratio`, and
`diagnostic_odds_ratio` provide overlap and association metrics.
`binary_crossentropy`, `categorical_crossentropy`,
`sparse_categorical_crossentropy`, `kullback_leibler_divergence`, and `poisson`
expose the corresponding loss values as metrics. Their capitalized aliases are
available.

`mean_squared_error`, `mean_absolute_error`,
`mean_absolute_percentage_error`, `root_mean_squared_error`, and
`mean_squared_logarithmic_error` provide scalar regression metrics.
`max_error`, `median_absolute_error`, `explained_variance`,
`mean_poisson_deviance`, and `mean_gamma_deviance` add robust and deviance
metrics; `median_absolute_error` requires `options.input_shape`. `mse`,
`psnr`, `ssim`, `uqi`, and `ncc` expose image-quality metrics.
`concordance_correlation`, `adjusted_r_square`,
`symmetric_mean_absolute_percentage_error`,
`median_absolute_percentage_error`, and `kendall_tau` add agreement, adjusted
fit, percentage-error, and rank metrics. `multilabel_accuracy`,
`multilabel_precision`, `multilabel_recall`, `multilabel_f1`, and
`multilabel_jaccard` provide macro multilabel metrics.
`precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `average_precision`, and
`mean_reciprocal_rank` add retrieval/ranking metrics. `brier_score`,
`negative_log_likelihood`, `expected_calibration_error`,
`maximum_calibration_error`, and `calibration_curve` cover probability
calibration. `pixel_accuracy`, `mean_pixel_accuracy`, `mean_dice`,
`frequency_weighted_iou`, and `mean_specificity` add segmentation metrics.
`token_accuracy`, `sequence_accuracy`, `masked_token_accuracy`,
`balanced_token_accuracy`, and `top_k_token_accuracy` cover token
classification. `cross_entropy`, `perplexity`, and `bits_per_token` cover
language-model scoring. `edit_distance`, `word_error_rate`, and
`character_error_rate` cover sequence errors. `normalized_edit_distance`,
`sequence_error_rate`, and `accuracy_at_edit_distance` add normalized and
thresholded sequence metrics. `box_iou`, `box_accuracy_at_iou`,
`box_center_distance`, `box_corner_error`, and `box_diou` cover bounding-box
quality. `forecast_bias`, `theil_u`, `durbin_watson`,
`lag_one_autocorrelation`, and `tracking_signal` cover forecast diagnostics.
`categorical_dice`, `categorical_jaccard`, `categorical_tversky`,
`categorical_sensitivity`, and `categorical_specificity` add multiclass
segmentation metrics. `rand_index`, `pairwise_f1`, `adjusted_rand_index`,
`homogeneity`, and `completeness` add clustering metrics; `v_measure`,
`fowlkes_mallows_score`, `calinski_harabasz_index`, `davies_bouldin_index`, and
`silhouette_score` extend internal and feature-space clustering quality.
`macro_precision`, `macro_recall`, `weighted_precision`, `weighted_recall`, and
`micro_f1` add multiclass averaging metrics; `multilabel_micro_precision`,
`multilabel_micro_recall`, `multilabel_micro_f1`,
`multilabel_weighted_precision`, and `multilabel_weighted_recall` extend
multilabel averaging; `multilabel_specificity`,
`multilabel_balanced_accuracy`, `multilabel_prevalence`,
`multilabel_accuracy_per_class`, and `multilabel_false_positive_rate` add
per-class diagnostics; `multilabel_negative_predictive_value`,
`multilabel_false_discovery_rate`, `multilabel_false_omission_rate`,
`multilabel_markedness`, and `multilabel_informedness` add diagnostic ratios.
`prediction_interval_coverage`, `average_interval_width`, `interval_penalty`,
`interval_score`, and `coverage_error` evaluate prediction intervals.
`quantile_loss`, `mean_pinball_loss`, `crps`, `weighted_interval_score`, and
`quantile_calibration_error` cover probabilistic forecasts.
`demographic_parity_difference`, `equal_opportunity_difference`,
`equalized_odds_difference`, `predictive_parity_difference`, and
`disparate_impact_ratio` add fairness diagnostics; `accuracy_parity_difference`,
`false_positive_rate_difference`, `false_negative_rate_difference`,
`treatment_equality`, and `negative_predictive_value_difference` extend group
comparisons. `keypoint_distance`, `keypoint_accuracy`, `pck`,
`visible_keypoint_ratio`, and `keypoint_recall_at_threshold` cover pose
evaluation; `nme`, `keypoint_failure_rate`, `per_keypoint_error`, `oks`, and
`visible_keypoint_count` extend it. Their capitalized aliases are available.

`binary_accuracy`, `categorical_accuracy`, `sparse_categorical_accuracy`, `top_k_categorical_accuracy`, `sparse_top_k_categorical_accuracy`, `f1_score`, `precision`, `recall`, `fbeta_score`, `matthews_corrcoef`, `cohen_kappa`, `r_square`, `pearson_correlation`, `mean_iou`, `multilabel_confusion_matrix`, `hamming_loss`, `hamming_distance`, `auc`, `sensitivity_at_specificity`, `specificity_at_sensitivity`, `precision_at_recall`, `recall_at_precision`, `geometric_mean`, `harmonic_mean`, `multiclass_f1` | further classification metrics |
| Normalization layers | `group`, `instance`, `layer`, `weight`, `spectral`, `filter_response_normalization`, `poincare_normalize`, `rms_normalization`, `unit_normalization`, `standardize`, `local_response_normalization` | further normalization variants |
| Other layers | `poisson`, `quantization`, `maxout`, `tlu`, `polynomial_crossing`, `sparsemax`, `adaptive_average_pooling_1d`, `adaptive_max_pooling_1d`, `adaptive_average_pooling_2d`, `adaptive_max_pooling_2d`, `adaptive_average_pooling_3d`, `adaptive_max_pooling_3d`, `netvlad`, `max_unpooling_2d`, `snake`, `gelu`, `spatial_pyramid_pooling_2d`, `esn`, `multi_head_attention`, `noisy_dense`, `stochastic_depth`, `gaussian_noise`, `gaussian_dropout`, `dropout`, `activity_regularization`, `rescaling`, `max_pool2d`, `avg_pool2d`, `global_avg_pool2d`, `global_max_pool2d`, `flatten`, `permute`, `repeat_vector`, `reshape`, `up_sampling2d`, `zero_padding2d`, `add`, `subtract`, `multiply`, `average`, `concatenate`, `spatial_dropout`, `spatial_dropout1d`, `spatial_dropout2d`, `spatial_dropout3d`, `alpha_dropout`, `center_crop`, `random_crop`, `random_flip`, `resizing`, `random_rotation`, `random_brightness`, `random_contrast`, `random_saturation`, `random_hue`, `random_translation`, `random_shear`, `random_gamma`, `random_invert`, `random_solarize`, `crf`, `max_pool1d`, `avg_pool1d`, `max_pool3d`, `avg_pool3d`, `global_avg_pool3d`, `cropping1d`, `cropping2d`, `cropping3d`, `zero_padding1d`, `zero_padding3d`, `global_avg_pool1d`, `global_max_pool1d`, `global_max_pool3d`, `global_avg_pool`, `global_max_pool`, `dense`, `embedding`, `activation`, `softmax`, `batch_normalization`, `conv1d`, `conv2d`, `depthwise_conv2d`, `separable_conv2d`, `conv2d_transpose`, `conv3d`, `conv1d_transpose`, `conv3d_transpose`, `up_sampling1d`, `up_sampling3d`, `scaled_dot_product_attention`, `dot_product_attention`, `additive_attention`, `attention`, `causal_mask`, `sinusoidal_positional_encoding`, `learned_positional_embedding`, `positional_encoding`, `padding_mask`, `relative_position_bias`, `feed_forward`, `position_wise_feed_forward`, `transformer_encoder_block`, `transformer_encoder`, `token_position_embedding`, `masked_multi_head_attention`, `cross_attention`, `transformer_decoder_block`, `transformer_decoder`, `transformer`, `rnn_cell`, `lstm_cell`, `gru_cell`, `simple_rnn`, `lstm`, `gru`, `rnn`, `bidirectional_simple_rnn`, `bidirectional_lstm`, `deep_rnn`, `sequence_mask`, `masking`, `masked_softmax`, `masked_mean`, `masked_max` | further layers |
| Optimizers | `LAMB`, `NovoGrad`, `LazyAdam`, `Yogi`, `AdamW`, `SGDW` (with momentum), `RectifiedAdam`, `Adam`, `Nadam`, `Adagrad`, `Adadelta`, `Momentum`, `CenteredRMSprop`, `ProximalAdagrad`, `Ftrl`, `AMSGrad`, `Lion`, `Adamax`, `RMSprop`, `ConditionalGradient` (Frobenius/nuclear), `MovingAverage`, `Lookahead`, `WeightDecay`, `clip_by_norm`, `clip_by_global_norm`, `exponential_moving_average`, `gradient_accumulation`, `apply_gradients`, `exponential_decay`, `cosine_decay`, `polynomial_decay`, `inverse_time_decay`, `piecewise_constant` | further optimizer wrappers |
| Image | horizontal/vertical flips, brightness, contrast, saturation/hue, random color/crop augmentation, HSV-in-YIQ, gamma, RGB/HSV/YUV/YIQ/grayscale conversion, histogram equalization, nearest/bilinear/bicubic/area resize, `crop_and_resize`, bounding-box pad/crop/resize, `central_crop`, `sharpness`, `blend`, `dense_image_warp`, `gaussian_filter2d`, `median_filter2d`, `mean_filter2d`, `sobel_edges`, `transform`, `compose_transforms`, `angles_to_projective_transforms`, `translations_to_projective_transforms`, `flat_transforms_to_matrices`, `matrices_to_flat_transforms`, `shear_x`, `shear_y`, `translate`, `rotate`, `cutout`, `random_cutout`, `random_hsv_in_yiq`, `random_flip_left_right`, `random_flip_up_down`, `random_rotate`, `random_translate`, `random_shear`, `random_gamma`, `random_invert`, `random_solarize`, `random_posterize`, `random_equalize`, `box_blur`, `sharpen`, `emboss`, `edge_detect`, `motion_blur`, `dilate2d`, `erode2d`, `morphological_gradient`, `threshold`, `invert`, `transpose_image`, `rotate90`, `rotate180`, `rotate270`, `random_rotate90`, `rgb_to_ycbcr`, `ycbcr_to_rgb`, `rgb_to_ypbpr`, `rgb_to_xyz`, `xyz_to_rgb`, `add_gaussian_noise`, `salt_and_pepper_noise`, `speckle_noise`, `poisson_noise`, `contrast_stretch`, `mse`, `psnr`, `ssim`, `uqi`, `ncc`, `solarize`, `posterize`, `mixup`, `cutmix`, `erase`, `laplacian`, `prewitt`, `scharr`, `high_pass`, `unsharp_mask`, `rgb_to_hsl`, `hsl_to_rgb`, `rgb_to_lab`, `lab_to_rgb`, `luminance`, `xyz_to_luv`, `luv_to_xyz`, `rgb_to_luv`, `luv_to_rgb`, `lab_to_luv`, `mae`, `rmse`, `sam`, `ergas`, `scc`, `zoom`, `zoom_to_fit`, `pad_to_square`, `center_crop_to_size`, `crop_to_size`, `pad_constant`, `pad_reflect`, `pad_symmetric`, `pad_to_size`, `pad_to_aspect_ratio`, `affine_transform`, `perspective_transform`, `translation_matrix`, `rotation_matrix`, `affine_matrix` | further warps and color transforms |
| Callbacks | `TimeStopping`, `TerminateOnNaN`, `BackupAndRestore`, `CSVLogger`, `TQDMProgressBar`, `EarlyStopping`, `History`, `ModelCheckpoint`, `LambdaCallback`, `ProgbarLogger`, `LearningRateScheduler`, `ReduceLROnPlateau`, `TensorBoard`, `WarmupScheduler`, `CosineAnnealingScheduler` | further progress reporting |
| RNN/text/seq2seq | CRF scores, log-likelihood/log-norm, Viterbi/constrained decode, sequence mask/reverse, and padding | further text and sequence-to-sequence addons |

## Tests

```sh
TENSORFLOW_ROOT="../tensorflow-lua/third_party/libtensorflow" ./scripts/test.sh
```

The suite is dependency-free and uses a sibling `tensorflow-lua` checkout by
default.

## Support

Support is optional and never unlocks features. See the organization support
page: <https://github.com/numeric-lua/.github/blob/main/SUPPORT.md>.

## License

BSD-3-Clause.
