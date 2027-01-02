local tf = require("tensorflow")
local Ops = require("tensorflow_addons.ops")
local Image = require("tensorflow_addons.image")

local Losses = {}

local function prepare(graph, labels, predictions, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.clip_by_value(graph, predictions, 1e-7, 1 - 1e-7,
    name .. "/clipped", dtype)
  return labels, predictions
end

local function reduce_elementwise(graph, values, options, name, dtype,
    default_reduction)
  local reduction = options.reduction or default_reduction or "mean"
  if reduction == "none" then return values end
  if reduction == "sum" then
    return Ops.sum_all(graph, values, name .. "/sum", dtype)
  end
  if reduction ~= "mean" and reduction ~= "sum_over_batch_size" then
    error(name .. " reduction must be 'none', 'mean', or 'sum'", 5)
  end
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    dtype), { 0 }, name .. "/mean", dtype)
end

local function pack_int32(graph, values, name)
  local inputs = {}
  for index, value in ipairs(values) do
    if type(value) == "number" then
      inputs[index] = tf.constant(graph, value, name .. "/" .. index, "int32")
    else
      inputs[index] = value
    end
  end
  local desc = graph:new_operation("Pack", name)
  desc:add_inputs(inputs)
  desc:set_type("T", "int32")
  desc:set_int("axis", 0)
  desc:set_int("N", #inputs)
  return desc:finish()
end

local function reshape_dynamic(graph, input, shape, name, dtype)
  local desc = graph:new_operation("Reshape", name)
  desc:add_input(input)
  desc:add_input(pack_int32(graph, shape, name .. "/shape"))
  desc:set_type("T", dtype)
  desc:set_type("Tshape", "int32")
  return desc:finish()
end

local function tile_dynamic(graph, input, multiples, name, dtype)
  local desc = graph:new_operation("Tile", name)
  desc:add_input(input)
  desc:add_input(pack_int32(graph, multiples, name .. "/multiples"))
  desc:set_type("T", dtype)
  desc:set_type("Tmultiples", "int32")
  return desc:finish()
end

local function dimension(graph, input, index, name, dtype)
  local shape = tf.shape(graph, input, name .. "/shape", dtype)
  local position = tf.constant(graph, index, name .. "/index", "int32")
  return tf.gather(graph, shape, position, 0, name, "int32")
end

local function matmul(graph, a, b, transpose_a, transpose_b, name, dtype)
  local desc = graph:new_operation("MatMul", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", dtype)
  desc:set_bool("transpose_a", transpose_a == true)
  desc:set_bool("transpose_b", transpose_b == true)
  return desc:finish()
end

local function transpose(graph, input, perm, name, dtype)
  return tf.transpose(graph, input, perm, name, dtype)
end

local function identity_matrix(graph, count, name, dtype)
  local start = tf.constant(graph, 0, name .. "/start", "int32")
  local delta = tf.constant(graph, 1, name .. "/delta", "int32")
  local desc = graph:new_operation("Range", name .. "/range")
  desc:add_input(start)
  desc:add_input(count)
  desc:add_input(delta)
  desc:set_type("Tidx", "int32")
  local indices = desc:finish()
  local row = tf.reshape(graph, indices, { -1, 1 }, name .. "/row", "int32")
  local column = tf.reshape(graph, indices, { 1, -1 }, name .. "/column",
    "int32")
  local same = Ops.equal(graph, row, column, name .. "/equal", "int32")
  return tf.cast(graph, same, "bool", dtype, name)
end

-- Stable log-softmax cross entropy for a square batch similarity matrix whose
-- rows are already normalized target distributions (the N-pairs formulation).
local function softmax_cross_entropy(graph, logits, targets, name, dtype)
  local maximum = tf.reduce_max(graph, logits, { 1 }, name .. "/maximum",
    dtype, true)
  local shifted = tf.sub(graph, logits, maximum, name .. "/shifted", dtype)
  local exponentials = tf.exp(graph, shifted, name .. "/exponentials", dtype)
  local total = tf.reduce_sum(graph, exponentials, { 1 }, name .. "/total",
    dtype, true)
  local log_total = tf.log(graph, total, name .. "/log_total", dtype)
  local log_probabilities = tf.sub(graph, shifted, log_total,
    name .. "/log_probabilities", dtype)
  local weighted = tf.mul(graph, targets, log_probabilities,
    name .. "/weighted", dtype)
  local row_loss = tf.reduce_sum(graph, weighted, { 1 },
    name .. "/row_loss", dtype, false)
  local negative = tf.constant(graph, -1, name .. "/negative", dtype)
  row_loss = tf.mul(graph, negative, row_loss, name .. "/positive_row_loss",
    dtype)
  return tf.reduce_mean(graph, row_loss, { 0 }, name, dtype)
end

local function npairs_common(graph, labels, adjacency, name, dtype)
  local row_sums = tf.reduce_sum(graph, adjacency, { 1 },
    name .. "/row_sums", dtype, true)
  local targets = tf.div(graph, adjacency, row_sums, name .. "/targets", dtype)
  return softmax_cross_entropy(graph, labels, targets, name, dtype)
end

-- Binary hinge loss, following the TensorFlow/Keras hinge contract.  Labels
-- are expected in {-1, 1}; each element is max(0, margin - label * prediction).
-- The default reduction matches Keras' "sum_over_batch_size": "none", "mean",
-- and "sum" are also accepted.
function Losses.hinge(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "hinge_loss"
  local dtype = options.dtype or "float32"
  local margin = options.margin
  if margin == nil then margin = 1 end
  if type(margin) ~= "number" or margin ~= margin or margin < 0 or
      margin == math.huge then
    error("hinge margin must be a finite non-negative number", 4)
  end
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local product = tf.mul(graph, labels, predictions, name .. "/product", dtype)
  local violation = tf.sub(graph,
    tf.constant(graph, margin, name .. "/margin", dtype), product,
    name .. "/violation", dtype)
  local elementwise = Ops.maximum(graph, violation,
    tf.constant(graph, 0, name .. "/zero", dtype), name .. "/loss_values",
    dtype)
  return reduce_elementwise(graph, elementwise, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Hinge = Losses.hinge
Losses.hinge_loss = Losses.hinge

-- Kullback-Leibler divergence, following Keras' kl_divergence loss.  `labels`
-- and `predictions` are probability distributions along the last axis; each
-- example contributes sum(labels * log(labels / predictions)).  Zero labels
-- contribute zero, and predictions are floored by `options.epsilon` (default
-- 1e-7) to keep the result finite.
function Losses.kl_divergence(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "kl_divergence"
  local dtype = options.dtype or "float32"
  local epsilon = options.epsilon
  if epsilon == nil then epsilon = 1e-7 end
  if type(epsilon) ~= "number" or epsilon ~= epsilon or epsilon <= 0 or
      epsilon == math.huge then
    error("kl_divergence epsilon must be a finite positive number", 4)
  end
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local positive = Ops.greater(graph, labels, zero, name .. "/positive", dtype)
  local safe_labels = tf.where(graph, positive, labels, one,
    name .. "/safe_labels", dtype)
  local safe_predictions = Ops.maximum(graph, predictions,
    tf.constant(graph, epsilon, name .. "/epsilon", dtype),
    name .. "/safe_predictions", dtype)
  local ratio = tf.div(graph, safe_labels, safe_predictions,
    name .. "/ratio", dtype)
  local log_ratio = tf.log(graph, ratio, name .. "/log_ratio", dtype)
  local terms = tf.mul(graph, safe_labels, log_ratio, name .. "/terms", dtype)
  local elementwise = tf.where(graph, positive, terms, zero,
    name .. "/loss_values", dtype)
  local per_example = tf.reduce_sum(graph, elementwise, { -1 },
    name .. "/per_example", dtype, false)
  return reduce_elementwise(graph, per_example, options, name, dtype,
    "sum_over_batch_size")
end

Losses.KLDivergence = Losses.kl_divergence
Losses.kl_divergence_loss = Losses.kl_divergence

-- Log-cosh loss, matching tfa.losses.LogCosh.  The stable form
-- |x| + softplus(-2|x|) - log(2) avoids overflow for large residuals.
function Losses.log_cosh(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "log_cosh_loss"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local difference = tf.sub(graph, predictions, labels,
    name .. "/difference", dtype)
  local absolute = tf.abs(graph, difference, name .. "/absolute", dtype)
  local scaled = tf.mul(graph, tf.constant(graph, -2,
    name .. "/negative_two", dtype), absolute, name .. "/scaled", dtype)
  local softplus = tf.nn.softplus(graph, scaled, name .. "/softplus", dtype)
  local log_two = tf.constant(graph, math.log(2), name .. "/log_two", dtype)
  local elementwise = tf.sub(graph, tf.add(graph, absolute, softplus,
    name .. "/stable_sum", dtype), log_two, name .. "/elementwise", dtype)
  local reduction = options.reduction or "sum_over_batch_size"
  if reduction == "none" then return elementwise end
  if reduction == "sum" then
    return Ops.sum_all(graph, elementwise, name .. "/sum", dtype)
  end
  if reduction ~= "mean" and reduction ~= "sum_over_batch_size" then
    error("log_cosh reduction must be 'none', 'mean', or 'sum'", 3)
  end
  return tf.reduce_mean(graph, Ops.flatten(graph, elementwise,
    name .. "/flat", dtype), { 0 }, name .. "/mean", dtype)
end

Losses.LogCosh = Losses.log_cosh

function Losses.focal(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "focal_loss"
  local dtype = options.dtype or "float32"
  local gamma = options.gamma or 2
  local alpha = options.alpha or 0.25
  labels, predictions = prepare(graph, labels, predictions, name, dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local alpha_op = tf.constant(graph, alpha, name .. "/alpha", dtype)
  local gamma_op = tf.constant(graph, gamma, name .. "/gamma", dtype)
  local positive = Ops.pow(graph, tf.sub(graph, one, predictions,
    name .. "/positive_base", dtype), gamma_op, name .. "/positive_pow", dtype)
  local negative = Ops.pow(graph, predictions, gamma_op,
    name .. "/negative_pow", dtype)
  local positive_loss = tf.mul(graph, tf.mul(graph, alpha_op, labels,
    name .. "/alpha_labels", dtype), tf.mul(graph, positive,
    tf.log(graph, predictions, name .. "/log_positive", dtype),
    name .. "/positive_term", dtype), name .. "/positive_loss", dtype)
  local negative_labels = tf.sub(graph, one, labels,
    name .. "/negative_labels", dtype)
  local negative_loss = tf.mul(graph, tf.mul(graph,
    tf.constant(graph, 1 - alpha, name .. "/one_minus_alpha", dtype),
    negative_labels, name .. "/negative_weighted", dtype),
    tf.mul(graph, negative, tf.log(graph, tf.sub(graph, one, predictions,
      name .. "/negative_base", dtype), name .. "/log_negative", dtype),
      name .. "/negative_term", dtype), name .. "/negative_loss", dtype)
  local loss = tf.mul(graph, tf.constant(graph, -1, name .. "/negative_one",
    dtype), tf.add(graph, positive_loss, negative_loss,
    name .. "/combined", dtype), name .. "/loss", dtype)
  return tf.reduce_mean(graph, loss, { 0, 1 }, name .. "/mean", dtype)
end

function Losses.dice(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "dice_loss"
  local dtype = options.dtype or "float32"
  local smooth = options.smooth or 1
  labels, predictions = prepare(graph, labels, predictions, name, dtype)
  local intersection = Ops.sum_all(graph, tf.mul(graph, labels, predictions,
    name .. "/product", dtype), name .. "/intersection", dtype)
  local label_sum = Ops.sum_all(graph, labels, name .. "/label_sum", dtype)
  local prediction_sum = Ops.sum_all(graph, predictions,
    name .. "/prediction_sum", dtype)
  local numerator = tf.add(graph, tf.mul(graph,
    tf.constant(graph, 2, name .. "/two", dtype), intersection,
    name .. "/twice_intersection", dtype),
    tf.constant(graph, smooth, name .. "/smooth", dtype),
    name .. "/numerator", dtype)
  local denominator = tf.add(graph, tf.add(graph, label_sum, prediction_sum,
    name .. "/sum", dtype), tf.constant(graph, smooth, name .. "/smooth_den",
    dtype), name .. "/denominator", dtype)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    tf.div(graph, numerator, denominator, name .. "/coefficient", dtype),
    name .. "/loss", dtype)
end

function Losses.tversky(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "tversky_loss"
  local dtype = options.dtype or "float32"
  local alpha = options.alpha or 0.5
  local beta = options.beta or 0.5
  local smooth = options.smooth or 1
  labels, predictions = prepare(graph, labels, predictions, name, dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local true_positive = tf.mul(graph, labels, predictions,
    name .. "/true_positive_tensor", dtype)
  local false_positive = tf.mul(graph, tf.sub(graph, one, labels,
    name .. "/one_minus_labels", dtype), predictions,
    name .. "/false_positive_tensor", dtype)
  local false_negative = tf.mul(graph, labels, tf.sub(graph, one, predictions,
    name .. "/one_minus_predictions", dtype),
    name .. "/false_negative_tensor", dtype)
  local tp = Ops.sum_all(graph, true_positive, name .. "/tp", dtype)
  local fp = Ops.sum_all(graph, false_positive, name .. "/fp", dtype)
  local fn = Ops.sum_all(graph, false_negative, name .. "/fn", dtype)
  local numerator = tf.add(graph, tp, tf.constant(graph, smooth,
    name .. "/smooth", dtype), name .. "/numerator", dtype)
  local denominator = tf.add(graph, numerator, tf.add(graph,
    tf.mul(graph, tf.constant(graph, alpha, name .. "/alpha", dtype), fp,
      name .. "/alpha_fp", dtype),
    tf.mul(graph, tf.constant(graph, beta, name .. "/beta", dtype), fn,
      name .. "/beta_fn", dtype), name .. "/weighted_errors", dtype),
    name .. "/denominator", dtype)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_result", dtype),
    tf.div(graph, numerator, denominator, name .. "/coefficient", dtype),
    name .. "/loss", dtype)
end

function Losses.giou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "giou_loss"
  local dtype = options.dtype or "float32"
  local epsilon = options.epsilon or options.eps or 1e-7
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local true_boxes = Ops.split(graph, labels, 4, -1, name .. "/true_boxes",
    dtype)
  local pred_boxes = Ops.split(graph, predictions, 4, -1, name .. "/pred_boxes",
    dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local function ordered(boxes, prefix)
    local x1 = Ops.minimum(graph, boxes[1], boxes[3], prefix .. "/x1", dtype)
    local y1 = Ops.minimum(graph, boxes[2], boxes[4], prefix .. "/y1", dtype)
    local x2 = Ops.maximum(graph, boxes[1], boxes[3], prefix .. "/x2", dtype)
    local y2 = Ops.maximum(graph, boxes[2], boxes[4], prefix .. "/y2", dtype)
    return x1, y1, x2, y2
  end
  local tx1, ty1, tx2, ty2 = ordered(true_boxes, name .. "/true")
  local px1, py1, px2, py2 = ordered(pred_boxes, name .. "/pred")
  local true_width = tf.sub(graph, tx2, tx1, name .. "/true_width", dtype)
  local true_height = tf.sub(graph, ty2, ty1, name .. "/true_height", dtype)
  local pred_width = tf.sub(graph, px2, px1, name .. "/pred_width", dtype)
  local pred_height = tf.sub(graph, py2, py1, name .. "/pred_height", dtype)
  local true_area = tf.mul(graph, true_width, true_height,
    name .. "/true_area", dtype)
  local pred_area = tf.mul(graph, pred_width, pred_height,
    name .. "/pred_area", dtype)
  local intersect_x1 = Ops.maximum(graph, tx1, px1,
    name .. "/intersect_x1", dtype)
  local intersect_y1 = Ops.maximum(graph, ty1, py1,
    name .. "/intersect_y1", dtype)
  local intersect_x2 = Ops.minimum(graph, tx2, px2,
    name .. "/intersect_x2", dtype)
  local intersect_y2 = Ops.minimum(graph, ty2, py2,
    name .. "/intersect_y2", dtype)
  local intersect_width = Ops.maximum(graph, tf.sub(graph, intersect_x2,
    intersect_x1, name .. "/intersect_width_raw", dtype), zero,
    name .. "/intersect_width", dtype)
  local intersect_height = Ops.maximum(graph, tf.sub(graph, intersect_y2,
    intersect_y1, name .. "/intersect_height_raw", dtype), zero,
    name .. "/intersect_height", dtype)
  local intersection = tf.mul(graph, intersect_width, intersect_height,
    name .. "/intersection", dtype)
  local union = tf.sub(graph, tf.add(graph, true_area, pred_area,
    name .. "/area_sum", dtype), intersection, name .. "/union", dtype)
  local enclose_x1 = Ops.minimum(graph, tx1, px1,
    name .. "/enclose_x1", dtype)
  local enclose_y1 = Ops.minimum(graph, ty1, py1,
    name .. "/enclose_y1", dtype)
  local enclose_x2 = Ops.maximum(graph, tx2, px2,
    name .. "/enclose_x2", dtype)
  local enclose_y2 = Ops.maximum(graph, ty2, py2,
    name .. "/enclose_y2", dtype)
  local enclose_width = tf.sub(graph, enclose_x2, enclose_x1,
    name .. "/enclose_width", dtype)
  local enclose_height = tf.sub(graph, enclose_y2, enclose_y1,
    name .. "/enclose_height", dtype)
  local enclose_area = tf.mul(graph, enclose_width, enclose_height,
    name .. "/enclose_area", dtype)
  local iou = Ops.clean_div(graph, intersection, union, name .. "/iou", dtype,
    epsilon)
  local penalty = Ops.clean_div(graph, tf.sub(graph, enclose_area, union,
    name .. "/penalty_raw", dtype), enclose_area, name .. "/penalty", dtype,
    epsilon)
  local giou = tf.sub(graph, iou, penalty, name .. "/giou", dtype)
  local loss_values = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    dtype), giou, name .. "/loss_values", dtype)
  return tf.reduce_mean(graph, Ops.flatten(graph, loss_values,
    name .. "/loss_flat", dtype), { 0 }, name .. "/loss", dtype)
end

Losses.giou_loss = Losses.giou

function Losses.contrastive(graph, labels, left, right, options)
  options = options or {}
  local name = options.name or "contrastive_loss"
  local dtype = options.dtype or "float32"
  local margin = options.margin or 1
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  local delta = tf.sub(graph, left, right, name .. "/delta", dtype)
  local squared = tf.square(graph, delta, name .. "/squared", dtype)
  local distances = tf.reduce_sum(graph, squared, { 1 }, name .. "/squared_distance",
    dtype)
  local distance = tf.sqrt(graph, distances, name .. "/distance", dtype)
  local half = tf.constant(graph, 0.5, name .. "/half", dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local margin_op = tf.constant(graph, margin, name .. "/margin", dtype)
  local positive = tf.mul(graph, half, tf.mul(graph, labels,
    tf.square(graph, distance, name .. "/positive_square", dtype),
    name .. "/positive_weighted", dtype), name .. "/positive", dtype)
  local negative_distance = Ops.maximum(graph, tf.sub(graph, margin_op,
    distance, name .. "/margin_minus_distance", dtype),
    tf.constant(graph, 0, name .. "/zero", dtype), name .. "/negative_distance",
    dtype)
  local negative = tf.mul(graph, half, tf.mul(graph,
    tf.sub(graph, one, labels, name .. "/one_minus_labels", dtype),
    tf.square(graph, negative_distance, name .. "/negative_square", dtype),
    name .. "/negative_weighted", dtype), name .. "/negative", dtype)
  return tf.reduce_mean(graph, tf.add(graph, positive, negative,
    name .. "/loss_values", dtype), { 0 }, name .. "/loss", dtype)
end

-- Pinball / quantile loss, matching tfa.losses.pinball_loss.  The default
-- reduction is the mean over every element; "none" keeps the elementwise
-- values and "sum" totals them.
function Losses.pinball(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "pinball_loss"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local tau_value = options.tau
  if tau_value == nil then tau_value = 0.5 end
  local tau
  if type(tau_value) == "number" then
    if tau_value ~= tau_value or tau_value < 0 or tau_value > 1 then
      error("pinball tau must be a number in [0, 1]", 4)
    end
    tau = tf.constant(graph, tau_value, name .. "/tau", dtype)
  else
    tau = tf.cast(graph, tau_value, tau_value.dtype or dtype, dtype,
      name .. "/tau")
  end
  local delta = tf.sub(graph, labels, predictions, name .. "/delta", dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local positive = tf.mul(graph, tau, delta, name .. "/positive", dtype)
  local tau_minus_one = tf.sub(graph, tau, one, name .. "/tau_minus_one",
    dtype)
  local negative = tf.mul(graph, tau_minus_one, delta,
    name .. "/negative", dtype)
  local values = Ops.maximum(graph, positive, negative,
    name .. "/loss_values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype, "mean")
end

Losses.PinballLoss = Losses.pinball
Losses.pinball_loss = Losses.pinball

-- Sigmoid focal cross entropy, matching tfa.losses.sigmoid_focal_crossentropy.
-- The default reduction is "none", like the TensorFlow Addons function;
-- "mean" and "sum" are also accepted.
function Losses.sigmoid_focal_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "sigmoid_focal_crossentropy"
  local dtype = options.dtype or "float32"
  local alpha = options.alpha
  if alpha == nil then alpha = 0.25 end
  if alpha ~= false and (type(alpha) ~= "number" or alpha ~= alpha or
      alpha < 0 or alpha > 1) then
    error("sigmoid_focal_crossentropy alpha must be a number in [0, 1]", 4)
  end
  local gamma = options.gamma
  if gamma == nil then gamma = 2 end
  if gamma ~= false and (type(gamma) ~= "number" or gamma ~= gamma or
      gamma < 0) then
    error("sigmoid_focal_crossentropy gamma must be a non-negative number", 4)
  end
  local from_logits = options.from_logits == true
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    dtype, name .. "/predictions")
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local negative_one = tf.constant(graph, -1, name .. "/negative_one", dtype)
  local binary_cross_entropy, prediction_probability
  if from_logits then
    local zero = tf.constant(graph, 0, name .. "/zero", dtype)
    local positive_logits = Ops.maximum(graph, predictions, zero,
      name .. "/positive_logits", dtype)
    local absolute_logits = tf.abs(graph, predictions,
      name .. "/absolute_logits", dtype)
    local negative_absolute = tf.mul(graph, negative_one, absolute_logits,
      name .. "/negative_absolute", dtype)
    local softplus = tf.nn.softplus(graph, negative_absolute,
      name .. "/softplus", dtype)
    local weighted_logits = tf.mul(graph, predictions, labels,
      name .. "/weighted_logits", dtype)
    binary_cross_entropy = tf.add(graph, tf.sub(graph, positive_logits,
      weighted_logits, name .. "/logit_difference", dtype), softplus,
      name .. "/cross_entropy", dtype)
    prediction_probability = tf.nn.sigmoid(graph, predictions,
      name .. "/sigmoid", dtype)
  else
    local clipped = tf.clip_by_value(graph, predictions, 1e-7, 1 - 1e-7,
      name .. "/clipped", dtype)
    local log_positive = tf.log(graph, clipped, name .. "/log_positive", dtype)
    local one_minus_labels = tf.sub(graph, one, labels,
      name .. "/one_minus_labels", dtype)
    local one_minus_clipped = tf.sub(graph, one, clipped,
      name .. "/one_minus_clipped", dtype)
    local log_negative = tf.log(graph, one_minus_clipped,
      name .. "/log_negative", dtype)
    local positive = tf.mul(graph, labels, log_positive,
      name .. "/positive", dtype)
    local negative = tf.mul(graph, one_minus_labels, log_negative,
      name .. "/negative", dtype)
    binary_cross_entropy = tf.mul(graph, negative_one,
      tf.add(graph, positive, negative, name .. "/log_sum", dtype),
      name .. "/cross_entropy", dtype)
    prediction_probability = predictions
  end
  local one_minus_labels = tf.sub(graph, one, labels,
    name .. "/probability_one_minus_labels", dtype)
  local positive_probability = tf.mul(graph, labels, prediction_probability,
    name .. "/positive_probability", dtype)
  local one_minus_probability = tf.sub(graph, one, prediction_probability,
    name .. "/one_minus_probability", dtype)
  local negative_probability = tf.mul(graph, one_minus_labels,
    one_minus_probability, name .. "/negative_probability", dtype)
  local p_t = tf.add(graph, positive_probability, negative_probability,
    name .. "/p_t", dtype)
  local loss = binary_cross_entropy
  if alpha ~= false then
    local alpha_op = tf.constant(graph, alpha, name .. "/alpha", dtype)
    local one_minus_alpha = tf.constant(graph, 1 - alpha,
      name .. "/one_minus_alpha", dtype)
    local alpha_factor = tf.add(graph, tf.mul(graph, labels, alpha_op,
      name .. "/alpha_positive", dtype), tf.mul(graph, one_minus_labels,
      one_minus_alpha, name .. "/alpha_negative", dtype),
      name .. "/alpha_factor", dtype)
    loss = tf.mul(graph, loss, alpha_factor, name .. "/alpha_loss", dtype)
  end
  if gamma ~= false and gamma ~= 0 then
    local gamma_op = tf.constant(graph, gamma, name .. "/gamma", dtype)
    local one_minus_p_t = tf.sub(graph, one, p_t,
      name .. "/one_minus_p_t", dtype)
    local modulating = Ops.pow(graph, one_minus_p_t, gamma_op,
      name .. "/modulating_factor", dtype)
    loss = tf.mul(graph, loss, modulating, name .. "/focal_loss", dtype)
  end
  return reduce_elementwise(graph, loss, options, name, dtype, "none")
end

Losses.SigmoidFocalCrossEntropy = Losses.sigmoid_focal_crossentropy

function Losses.triplet(graph, anchor, positive, negative, options)
  options = options or {}
  local name = options.name or "triplet_loss"
  local dtype = options.dtype or "float32"
  local margin = options.margin or 1
  local anchor_flat = Ops.flatten(graph, anchor, name .. "/anchor_flat", dtype)
  local positive_flat = Ops.flatten(graph, positive, name .. "/positive_flat",
    dtype)
  local negative_flat = Ops.flatten(graph, negative, name .. "/negative_flat",
    dtype)
  local positive_delta = tf.sub(graph, anchor_flat, positive_flat,
    name .. "/positive_delta", dtype)
  local negative_delta = tf.sub(graph, anchor_flat, negative_flat,
    name .. "/negative_delta", dtype)
  local positive_distance = tf.sqrt(graph, Ops.sum_all(graph,
    tf.square(graph, positive_delta, name .. "/positive_square", dtype),
    name .. "/positive_distance", dtype), name .. "/positive_norm", dtype)
  local negative_distance = tf.sqrt(graph, Ops.sum_all(graph,
    tf.square(graph, negative_delta, name .. "/negative_square", dtype),
    name .. "/negative_distance", dtype), name .. "/negative_norm", dtype)
  local difference = tf.add(graph, tf.sub(graph, positive_distance,
    negative_distance, name .. "/distance_difference", dtype),
    tf.constant(graph, margin, name .. "/margin", dtype),
    name .. "/margin_difference", dtype)
  return Ops.maximum(graph, difference, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/loss", dtype)
end

-- N-pairs loss, matching tfa.losses.npairs_loss.  The prediction is the
-- [batch_size, batch_size] similarity matrix; labels are 1-D class ids.
function Losses.npairs_loss(graph, labels, similarity, options)
  options = options or {}
  local name = options.name or "npairs_loss"
  local dtype = options.dtype or similarity.dtype or "float32"
  local precision = similarity.dtype or "float32"
  similarity = tf.cast(graph, similarity, precision, dtype,
    name .. "/similarity")
  local label_dtype = labels.dtype or "int32"
  labels = tf.cast(graph, labels, label_dtype, "int32", name .. "/labels")
  local column = tf.reshape(graph, labels, { -1, 1 }, name .. "/column",
    "int32")
  local row = tf.reshape(graph, labels, { 1, -1 }, name .. "/row", "int32")
  local same = Ops.equal(graph, column, row, name .. "/same", "int32")
  local adjacency = tf.cast(graph, same, "bool", dtype, name .. "/adjacency")
  return npairs_common(graph, similarity, adjacency, name, dtype)
end

Losses.NpairsLoss = Losses.npairs_loss

-- Multilabel N-pairs loss, matching tfa.losses.npairs_multilabel_loss.  Labels
-- are [batch_size, num_classes] binary indicators; the adjacency matrix counts
-- shared labels and each row is normalized before the softmax cross entropy.
function Losses.npairs_multilabel_loss(graph, labels, similarity, options)
  options = options or {}
  local name = options.name or "npairs_multilabel_loss"
  local dtype = options.dtype or similarity.dtype or "float32"
  local precision = similarity.dtype or "float32"
  similarity = tf.cast(graph, similarity, precision, dtype,
    name .. "/similarity")
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  local counts = matmul(graph, labels, labels, false, true,
    name .. "/counts", dtype)
  return npairs_common(graph, similarity, counts, name, dtype)
end

Losses.NpairsMultilabelLoss = Losses.npairs_multilabel_loss

local function pairwise_distance(graph, embeddings, metric, name, dtype)
  local normal = string.lower(metric or "L2")
  if normal == "angular" then
    local squared = tf.square(graph, embeddings, name .. "/squared", dtype)
    local sums = tf.reduce_sum(graph, squared, { 1 }, name .. "/sums", dtype,
      true)
    local floor = tf.constant(graph, 1e-12, name .. "/angular_epsilon",
      dtype)
    local safe = Ops.maximum(graph, sums, floor, name .. "/angular_safe",
      dtype)
    local norm = tf.sqrt(graph, safe, name .. "/norm", dtype)
    local normalized = tf.div(graph, embeddings, norm,
      name .. "/normalized", dtype)
    local similarity = matmul(graph, normalized, normalized, false, true,
      name .. "/similarity", dtype)
    local one = tf.constant(graph, 1, name .. "/angular_one", dtype)
    local zero = tf.constant(graph, 0, name .. "/angular_zero", dtype)
    return Ops.maximum(graph, tf.sub(graph, one, similarity,
      name .. "/angular_raw", dtype), zero, name .. "/angular", dtype)
  end

  local squared = tf.square(graph, embeddings, name .. "/squared", dtype)
  local row_sums = tf.reduce_sum(graph, squared, { 1 }, name .. "/row_sums",
    dtype, true)
  local transposed = tf.transpose(graph, embeddings, { 1, 0 },
    name .. "/transposed", dtype)
  local transposed_squared = tf.square(graph, transposed,
    name .. "/transposed_squared", dtype)
  local column_sums = tf.reduce_sum(graph, transposed_squared, { 0 },
    name .. "/column_sums", dtype, true)
  local products = matmul(graph, embeddings, transposed, false, false,
    name .. "/products", dtype)
  local two = tf.constant(graph, 2, name .. "/distance_two", dtype)
  local zero = tf.constant(graph, 0, name .. "/distance_zero", dtype)
  local distances_squared = tf.sub(graph, tf.add(graph, row_sums, column_sums,
    name .. "/sum_squares", dtype), tf.mul(graph, two, products,
    name .. "/twice_products", dtype), name .. "/difference", dtype)
  distances_squared = Ops.maximum(graph, distances_squared, zero,
    name .. "/squared_distances", dtype)
  local error_mask = Ops.less_equal(graph, distances_squared, zero,
    name .. "/error_mask", dtype)
  local distances
  if normal == "squared-l2" then
    distances = distances_squared
  elseif normal == "l2" then
    local error_float = tf.cast(graph, error_mask, "bool", dtype,
      name .. "/error_float")
    local epsilon = tf.constant(graph, 1e-16, name .. "/distance_epsilon",
      dtype)
    local stable = tf.add(graph, distances_squared, tf.mul(graph, error_float,
      epsilon, name .. "/stable_offset", dtype), name .. "/stable", dtype)
    distances = tf.sqrt(graph, stable, name .. "/distances", dtype)
  else
    error("triplet_semihard_loss distance_metric must be 'L2', " ..
      "'squared-L2', or 'angular'", 4)
  end
  local valid = tf.cast(graph, Ops.logical_not(graph, error_mask,
    name .. "/valid_mask"), "bool", dtype, name .. "/valid")
  distances = tf.mul(graph, distances, valid, name .. "/masked", dtype)
  local batch_size = dimension(graph, embeddings, 0,
    name .. "/pairwise_batch_size", dtype)
  local identity = identity_matrix(graph, batch_size,
    name .. "/distance_identity", dtype)
  local one = tf.constant(graph, 1, name .. "/distance_one", dtype)
  local off_diagonals = tf.sub(graph, one, identity,
    name .. "/off_diagonals", dtype)
  return tf.mul(graph, distances, off_diagonals, name .. "/pairwise", dtype)
end

local function masked_minimum(graph, data, mask, name, dtype)
  local maximum = tf.reduce_max(graph, data, { 1 }, name .. "/maximum", dtype,
    true)
  local shifted = tf.sub(graph, data, maximum, name .. "/shifted", dtype)
  local masked = tf.mul(graph, shifted, mask, name .. "/masked", dtype)
  local minimum = tf.reduce_min(graph, masked, { 1 }, name .. "/minimum",
    dtype, true)
  return tf.add(graph, minimum, maximum, name, dtype)
end

local function masked_maximum(graph, data, mask, name, dtype)
  local minimum = tf.reduce_min(graph, data, { 1 }, name .. "/minimum", dtype,
    true)
  local shifted = tf.sub(graph, data, minimum, name .. "/shifted", dtype)
  local masked = tf.mul(graph, shifted, mask, name .. "/masked", dtype)
  local maximum = tf.reduce_max(graph, masked, { 1 }, name .. "/maximum",
    dtype, true)
  return tf.add(graph, maximum, minimum, name, dtype)
end

-- Semi-hard triplet loss, matching tfa.losses.triplet_semihard_loss.  Labels
-- are 1-D class ids and predictions are [batch_size, embedding_dim] vectors.
function Losses.triplet_semihard_loss(graph, labels, embeddings, options)
  options = options or {}
  local name = options.name or "triplet_semihard_loss"
  local source_dtype = options.dtype or embeddings.dtype or "float32"
  local dtype = source_dtype
  local restore = false
  if dtype == "float16" or dtype == "bfloat16" then
    dtype = "float32"
    restore = true
  end
  local margin = options.margin or 1
  if type(margin) ~= "number" or margin ~= margin then
    error("triplet_semihard_loss margin must be a number", 4)
  end
  local metric = options.distance_metric or "L2"
  if type(metric) ~= "string" then
    error("triplet_semihard_loss distance_metric must be a string", 4)
  end
  embeddings = tf.cast(graph, embeddings, source_dtype, dtype,
    name .. "/embeddings")
  labels = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/labels")

  local distances = pairwise_distance(graph, embeddings, metric, name, dtype)
  local column = tf.reshape(graph, labels, { -1, 1 }, name .. "/column",
    "int32")
  local row = tf.reshape(graph, labels, { 1, -1 }, name .. "/row", "int32")
  local adjacency_bool = Ops.equal(graph, column, row, name .. "/adjacency",
    "int32")
  local adjacency_not_bool = Ops.logical_not(graph, adjacency_bool,
    name .. "/adjacency_not")
  local adjacency = tf.cast(graph, adjacency_bool, "bool", dtype,
    name .. "/adjacency_float")
  local adjacency_not = tf.cast(graph, adjacency_not_bool, "bool", dtype,
    name .. "/adjacency_not_float")
  local batch_size = dimension(graph, embeddings, 0, name .. "/batch_size",
    dtype)
  local zip = tf.constant(graph, 1, name .. "/tile_one", "int32")
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)

  local distance_tile = tile_dynamic(graph, distances, { batch_size, zip },
    name .. "/distance_tile", dtype)
  local adjacency_not_tile = tile_dynamic(graph, adjacency_not_bool,
    { batch_size, zip }, name .. "/adjacency_not_tile", "bool")
  local transposed_distances = tf.transpose(graph, distances, { 1, 0 },
    name .. "/transposed_distances", dtype)
  local distance_column = tf.reshape(graph, transposed_distances, { -1, 1 },
    name .. "/distance_column", dtype)
  local mask = Ops.logical_and(graph, adjacency_not_tile,
    Ops.greater(graph, distance_tile, distance_column,
      name .. "/greater_distance", dtype), name .. "/mask")
  local mask_float = tf.cast(graph, mask, "bool", dtype, name .. "/mask_float")
  local mask_counts = tf.reduce_sum(graph, mask_float, { 1 },
    name .. "/mask_counts", dtype, true)
  local has_mask = Ops.greater(graph, mask_counts, zero,
    name .. "/has_mask", dtype)
  local mask_final = tf.transpose(graph, reshape_dynamic(graph, has_mask,
    { batch_size, batch_size }, name .. "/mask_final_flat", "bool"),
    { 1, 0 }, name .. "/mask_final", "bool")

  local negatives_outside = masked_minimum(graph, distance_tile, mask_float,
    name .. "/negatives_outside_flat", dtype)
  negatives_outside = transpose(graph, reshape_dynamic(graph,
    negatives_outside, { batch_size, batch_size },
    name .. "/negatives_outside_reshape", dtype), { 1, 0 },
    name .. "/negatives_outside", dtype)
  local negatives_inside = masked_maximum(graph, distances, adjacency_not,
    name .. "/negatives_inside_flat", dtype)
  negatives_inside = tile_dynamic(graph, negatives_inside, { zip, batch_size },
    name .. "/negatives_inside", dtype)
  local semi_hard = tf.where(graph, mask_final, negatives_outside,
    negatives_inside, name .. "/semi_hard", dtype)

  local margin_op = tf.constant(graph, margin, name .. "/margin", dtype)
  local loss_matrix = tf.add(graph, tf.sub(graph, distances, semi_hard,
    name .. "/distance_difference", dtype), margin_op,
    name .. "/loss_matrix", dtype)
  local identity = identity_matrix(graph, batch_size, name .. "/identity",
    dtype)
  local positive_mask = tf.sub(graph, adjacency, identity,
    name .. "/positive_mask", dtype)
  local positive_loss = Ops.maximum(graph, tf.mul(graph, loss_matrix,
    positive_mask, name .. "/positive_loss_values", dtype), zero,
    name .. "/positive_loss", dtype)
  local numerator = Ops.sum_all(graph, positive_loss,
    name .. "/positive_sum", dtype)
  local denominator = Ops.sum_all(graph, positive_mask,
    name .. "/positive_count", dtype)
  local loss = Ops.clean_div(graph, numerator, denominator, name, dtype, 1e-12)
  if restore then
    loss = tf.cast(graph, loss, dtype, source_dtype, name .. "/restored")
  end
  return loss
end

Losses.TripletSemiHardLoss = Losses.triplet_semihard_loss

-- Lifted structured loss, following tfa.losses.lifted_struct_loss.  Labels
-- are 1-D class ids and embeddings are unnormalized feature vectors.
function Losses.lifted(graph, labels, embeddings, options)
  options = options or {}
  local name = options.name or "lifted_struct_loss"
  local dtype = options.dtype or embeddings.dtype or "float32"
  local margin = options.margin
  if margin == nil then margin = 1 end
  if type(margin) ~= "number" or margin ~= margin or margin < 0 or
      margin == math.huge then
    error("lifted margin must be a finite non-negative number", 4)
  end
  embeddings = tf.cast(graph, embeddings, embeddings.dtype or dtype, dtype,
    name .. "/embeddings")
  labels = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/labels")
  local distances = pairwise_distance(graph, embeddings, "L2", name, dtype)
  local column = tf.reshape(graph, labels, { -1, 1 }, name .. "/column",
    "int32")
  local row = tf.reshape(graph, labels, { 1, -1 }, name .. "/row", "int32")
  local adjacency = Ops.equal(graph, column, row, name .. "/adjacency", "int32")
  local adjacency_float = tf.cast(graph, adjacency, "bool", dtype,
    name .. "/adjacency_float")
  local adjacency_not = tf.cast(graph, Ops.logical_not(graph, adjacency,
    name .. "/adjacency_not"), "bool", dtype, name .. "/adjacency_not_float")
  local margin_op = tf.constant(graph, margin, name .. "/margin", dtype)
  local diff = tf.sub(graph, margin_op, distances, name .. "/margin_difference",
    dtype)
  local row_minimums = tf.reduce_min(graph, diff, { 1 },
    name .. "/row_minimums", dtype, true)
  local shifted = tf.sub(graph, diff, row_minimums, name .. "/shifted", dtype)
  local masked = tf.mul(graph, shifted, adjacency_not,
    name .. "/masked_differences", dtype)
  local negative_maximums = tf.add(graph, tf.reduce_max(graph, masked, { 1 },
    name .. "/negative_maximums", dtype, true), row_minimums,
    name .. "/row_negative_maximums", dtype)
  local max_elements = tf.maximum(graph, negative_maximums,
    tf.transpose(graph, negative_maximums, { 1, 0 },
      name .. "/negative_maximums_transposed", dtype),
    name .. "/max_elements", dtype)
  local batch_size = dimension(graph, embeddings, 0, name .. "/batch_size",
    dtype)
  local diff_tiled = tile_dynamic(graph, diff, { batch_size, 1 },
    name .. "/diff_tiled", dtype)
  local mask_tiled = tile_dynamic(graph, adjacency_not, { batch_size, 1 },
    name .. "/mask_tiled", dtype)
  local max_vector = tf.reshape(graph, tf.transpose(graph, max_elements,
    { 1, 0 }, name .. "/max_elements_transposed", dtype), { -1, 1 },
    name .. "/max_vector", dtype)
  local exponentials = tf.exp(graph, tf.sub(graph, diff_tiled, max_vector,
    name .. "/exponential_differences", dtype),
    name .. "/exponentials", dtype)
  local masked_exponentials = tf.mul(graph, exponentials, mask_tiled,
    name .. "/masked_exponentials", dtype)
  local summed_exponentials = tf.reduce_sum(graph, masked_exponentials, { 1 },
    name .. "/summed_exponentials", dtype, true)
  local loss_exp_left = reshape_dynamic(graph, summed_exponentials,
    { batch_size, batch_size }, name .. "/loss_exp_left", dtype)
  local log_terms = tf.add(graph, loss_exp_left,
    tf.transpose(graph, loss_exp_left, { 1, 0 },
      name .. "/loss_exp_left_transposed", dtype), name .. "/log_terms", dtype)
  local loss_matrix = tf.add(graph, max_elements, tf.log(graph, log_terms,
    name .. "/log_loss_terms", dtype), name .. "/loss_matrix", dtype)
  loss_matrix = tf.add(graph, loss_matrix, distances,
    name .. "/loss_matrix_with_distances", dtype)
  local identity = identity_matrix(graph, batch_size, name .. "/identity",
    dtype)
  local positive_mask = tf.sub(graph, adjacency_float, identity,
    name .. "/positive_mask", dtype)
  local positive_count = tf.div(graph, Ops.sum_all(graph, positive_mask,
    name .. "/positive_count_raw", dtype), tf.constant(graph, 2,
    name .. "/two", dtype), name .. "/positive_count", dtype)
  local positive_loss = Ops.maximum(graph, tf.mul(graph, loss_matrix,
    positive_mask, name .. "/positive_loss_values", dtype),
    tf.constant(graph, 0, name .. "/zero", dtype), name .. "/positive_loss",
    dtype)
  local total = Ops.sum_all(graph, tf.square(graph, positive_loss,
    name .. "/squared_positive_loss", dtype), name .. "/total", dtype)
  total = tf.mul(graph, tf.constant(graph, 0.25, name .. "/quarter", dtype),
    total, name .. "/scaled_total", dtype)
  return Ops.clean_div(graph, total, positive_count, name, dtype, 1e-12)
end

Losses.LiftedStructLoss = Losses.lifted
Losses.lifted_struct_loss = Losses.lifted

-- Weighted kappa loss for ordinal multi-class predictions, following
-- tfa.losses.WeightedKappaLoss.
function Losses.weighted_kappa(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "cohen_kappa_loss"
  local dtype = options.dtype or predictions.dtype or "float32"
  local num_classes = options.num_classes
  if type(num_classes) ~= "number" or num_classes % 1 ~= 0 or
      num_classes < 2 then
    error("weighted_kappa requires num_classes >= 2", 4)
  end
  local weightage = options.weightage or options.weights or "quadratic"
  if weightage ~= "linear" and weightage ~= "quadratic" then
    error("weighted_kappa weightage must be 'linear' or 'quadratic'", 4)
  end
  local epsilon = options.epsilon
  if epsilon == nil then epsilon = 1e-6 end
  if type(epsilon) ~= "number" or epsilon ~= epsilon or epsilon <= 0 then
    error("weighted_kappa epsilon must be a positive number", 4)
  end
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local weight_values = {}
  for row = 0, num_classes - 1 do
    weight_values[row + 1] = {}
    for column = 0, num_classes - 1 do
      local difference = math.abs(row - column)
      if weightage == "quadratic" then difference = difference * difference end
      weight_values[row + 1][column + 1] = difference
    end
  end
  local weight_matrix = tf.constant(graph, weight_values,
    name .. "/weight_matrix", dtype)
  local label_values = {}
  local row_values = {}
  for index = 0, num_classes - 1 do
    label_values[index + 1] = index
    row_values[index + 1] = { index }
  end
  local column_vector = tf.constant(graph, row_values, name .. "/column_vector",
    dtype)
  local row_vector = tf.constant(graph, { label_values },
    name .. "/row_vector", dtype)
  local category_labels = matmul(graph, labels, column_vector, false, false,
    name .. "/category_labels", dtype)
  local batch_size = dimension(graph, labels, 0, name .. "/batch_size", dtype)
  local category_matrix = tile_dynamic(graph, category_labels, { 1,
    num_classes }, name .. "/category_matrix", dtype)
  local row_matrix = tile_dynamic(graph, row_vector, { batch_size, 1 },
    name .. "/row_matrix", dtype)
  local differences = tf.abs(graph, tf.sub(graph, category_matrix, row_matrix,
    name .. "/label_differences", dtype), name .. "/absolute_differences", dtype)
  if weightage == "quadratic" then
    differences = tf.square(graph, differences, name .. "/squared_differences",
      dtype)
  end
  local numerator = Ops.sum_all(graph, tf.mul(graph, differences, predictions,
    name .. "/weighted_predictions", dtype), name .. "/numerator", dtype)
  local label_distribution = tf.reduce_sum(graph, labels, { 0 },
    name .. "/label_distribution", dtype, true)
  local prediction_distribution = tf.reduce_sum(graph, predictions, { 0 },
    name .. "/prediction_distribution", dtype, true)
  local weighted_prediction_distribution = matmul(graph, weight_matrix,
    prediction_distribution, false, true,
    name .. "/weighted_prediction_distribution", dtype)
  local denominator = Ops.sum_all(graph, matmul(graph, label_distribution,
    weighted_prediction_distribution, false, false,
    name .. "/denominator_tensor", dtype), name .. "/denominator_raw", dtype)
  denominator = tf.div(graph, denominator, tf.cast(graph, batch_size,
    "int32", dtype, name .. "/batch_size_float"), name .. "/denominator",
    dtype)
  local ratio = Ops.clean_div(graph, numerator, denominator,
    name .. "/ratio", dtype)
  return tf.log(graph, tf.add(graph, ratio, tf.constant(graph, epsilon,
    name .. "/epsilon", dtype), name .. "/epsilon_sum", dtype), name, dtype)
end

Losses.WeightedKappaLoss = Losses.weighted_kappa
Losses.weighted_kappa_loss = Losses.weighted_kappa

-- Sparsemax loss computed from logits, following tfa.losses.SparsemaxLoss.
function Losses.sparsemax(graph, logits, labels, options)
  options = options or {}
  local name = options.name or "sparsemax_loss"
  local dtype = options.dtype or logits.dtype or "float32"
  local Layers = require("tensorflow_addons.layers")
  local projected = Layers.sparsemax(graph, logits, { dtype = dtype,
    input_shape = options.input_shape or logits.shape,
    name = name .. "/projection" }).output
  logits = tf.cast(graph, logits, logits.dtype or dtype, dtype,
    name .. "/logits")
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local half = tf.constant(graph, 0.5, name .. "/half", dtype)
  local positive = tf.greater(graph, projected, zero,
    name .. "/positive_support", dtype)
  local support_term = tf.mul(graph, projected, tf.sub(graph, logits,
    tf.mul(graph, half, projected, name .. "/half_sparsemax", dtype),
    name .. "/support_difference", dtype), name .. "/support_term", dtype)
  local zeros = tf.mul(graph, projected, zero, name .. "/zeros", dtype)
  local support_loss = tf.where(graph, positive, support_term, zeros,
    name .. "/support_loss", dtype)
  local label_term = tf.mul(graph, labels, tf.sub(graph,
    tf.mul(graph, half, labels, name .. "/half_labels", dtype), logits,
    name .. "/label_difference", dtype), name .. "/label_term", dtype)
  local elementwise = tf.reduce_sum(graph, tf.add(graph, support_loss,
    label_term, name .. "/elementwise_sum", dtype), { 1 },
    name .. "/elementwise", dtype, false)
  return reduce_elementwise(graph, elementwise, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SparsemaxLoss = Losses.sparsemax
Losses.sparsemax_loss = Losses.sparsemax
Losses.sparsemax_loss_from_logits = Losses.sparsemax

local function regression_values(graph, labels, predictions, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  return labels, predictions
end

function Losses.mean_squared_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_squared_error"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local difference = tf.sub(graph, target, output, name .. "/difference", dtype)
  local squared = tf.square(graph, difference, name .. "/squared", dtype)
  return reduce_elementwise(graph, squared, options, name, dtype,
    "sum_over_batch_size")
end

Losses.MeanSquaredError = Losses.mean_squared_error

function Losses.mean_absolute_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_absolute_error"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local difference = tf.sub(graph, target, output, name .. "/difference", dtype)
  local absolute = tf.abs(graph, difference, name .. "/absolute", dtype)
  return reduce_elementwise(graph, absolute, options, name, dtype,
    "sum_over_batch_size")
end

Losses.MeanAbsoluteError = Losses.mean_absolute_error

function Losses.mean_absolute_percentage_error(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "mean_absolute_percentage_error"
  local dtype = options.dtype or "float32"
  local epsilon = options.epsilon or 1e-7
  if type(epsilon) ~= "number" or epsilon <= 0 then
    error(name .. " epsilon must be positive", 3)
  end
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local difference = tf.sub(graph, target, output, name .. "/difference", dtype)
  local absolute = tf.abs(graph, difference, name .. "/absolute", dtype)
  local denominator = tf.maximum(graph, tf.abs(graph, target,
    name .. "/target_absolute", dtype), tf.constant(graph, epsilon,
    name .. "/epsilon_op", dtype), name .. "/denominator", dtype)
  local relative = tf.div(graph, absolute, denominator,
    name .. "/relative", dtype)
  local percentage = tf.mul(graph, relative, tf.constant(graph, 100,
    name .. "/hundred", dtype), name .. "/percentage", dtype)
  return reduce_elementwise(graph, percentage, options, name, dtype,
    "sum_over_batch_size")
end

Losses.MeanAbsolutePercentageError = Losses.mean_absolute_percentage_error

function Losses.mean_squared_logarithmic_error(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "mean_squared_logarithmic_error"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local target_log = tf.log(graph, tf.add(graph, one, tf.maximum(graph, target,
    zero, name .. "/target_nonnegative", dtype), name .. "/target_plus_one",
    dtype), name .. "/target_log", dtype)
  local output_log = tf.log(graph, tf.add(graph, one, tf.maximum(graph, output,
    zero, name .. "/output_nonnegative", dtype), name .. "/output_plus_one",
    dtype), name .. "/output_log", dtype)
  local difference = tf.sub(graph, target_log, output_log,
    name .. "/difference", dtype)
  local squared = tf.square(graph, difference, name .. "/squared", dtype)
  return reduce_elementwise(graph, squared, options, name, dtype,
    "sum_over_batch_size")
end

Losses.MeanSquaredLogarithmicError = Losses.mean_squared_logarithmic_error

function Losses.binary_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "binary_crossentropy"
  local dtype = options.dtype or "float32"
  local target, output, losses
  if options.from_logits == true then
    target = tf.cast(graph, labels, labels.dtype or dtype, dtype,
      name .. "/target")
    local zero = tf.constant(graph, 0, name .. "/zero", dtype)
    local one = tf.constant(graph, 1, name .. "/one", dtype)
    local positive = tf.maximum(graph, predictions, zero,
      name .. "/positive_logits", dtype)
    local weighted = tf.mul(graph, predictions, target,
      name .. "/weighted_logits", dtype)
    local softplus_negative = tf.log(graph, tf.add(graph, one,
      tf.exp(graph, tf.mul(graph, tf.constant(graph, -1,
        name .. "/negative_one_abs", dtype), tf.abs(graph, predictions,
        name .. "/abs_logits", dtype), name .. "/negative_abs_logits", dtype),
        name .. "/exp_negative_abs", dtype), name .. "/softplus_argument",
      dtype), name .. "/softplus_negative", dtype)
    losses = tf.add(graph, tf.sub(graph, positive, weighted,
      name .. "/logits_difference", dtype), softplus_negative,
      name .. "/logits_loss", dtype)
  else
    target, output = prepare(graph, labels, predictions, name, dtype)
    local one = tf.constant(graph, 1, name .. "/one", dtype)
    local positive = tf.mul(graph, target, tf.log(graph, output,
      name .. "/log_prediction", dtype), name .. "/positive", dtype)
    local negative = tf.mul(graph, tf.sub(graph, one, target,
      name .. "/one_minus_labels", dtype), tf.log(graph,
      tf.sub(graph, one, output, name .. "/one_minus_prediction", dtype),
      name .. "/log_one_minus_prediction", dtype), name .. "/negative", dtype)
    losses = tf.mul(graph, tf.constant(graph, -1, name .. "/negative_one",
      dtype), tf.add(graph, positive, negative, name .. "/terms", dtype),
      name .. "/losses", dtype)
  end
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.BinaryCrossentropy = Losses.binary_crossentropy

local function log_softmax(graph, logits, name, dtype)
  local maximum = tf.reduce_max(graph, logits, { 1 }, name .. "/maximum",
    dtype, true)
  local shifted = tf.sub(graph, logits, maximum, name .. "/shifted", dtype)
  local exponentials = tf.exp(graph, shifted, name .. "/exponentials", dtype)
  local total = tf.reduce_sum(graph, exponentials, { 1 }, name .. "/total",
    dtype, true)
  local log_total = tf.log(graph, total, name .. "/log_total", dtype)
  return tf.sub(graph, shifted, log_total, name .. "/log_probabilities", dtype)
end

local function categorical_losses(graph, labels, predictions, options, name,
    dtype)
  local target, output, log_probabilities
  if options.from_logits == true then
    target = tf.cast(graph, labels, labels.dtype or dtype, dtype,
      name .. "/target")
    log_probabilities = log_softmax(graph, predictions, name, dtype)
  else
    target, output = prepare(graph, labels, predictions, name, dtype)
    log_probabilities = tf.log(graph, output, name .. "/log_probabilities",
      dtype)
  end
  local weighted = tf.mul(graph, target, log_probabilities,
    name .. "/weighted", dtype)
  local summed = tf.reduce_sum(graph, weighted, { 1 }, name .. "/summed",
    dtype, false)
  return tf.mul(graph, tf.constant(graph, -1, name .. "/negative_one", dtype),
    summed, name .. "/losses", dtype)
end

function Losses.categorical_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_crossentropy"
  local dtype = options.dtype or "float32"
  local losses = categorical_losses(graph, labels, predictions, options, name,
    dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CategoricalCrossentropy = Losses.categorical_crossentropy

function Losses.sparse_categorical_crossentropy(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "sparse_categorical_crossentropy"
  local dtype = options.dtype or "float32"
  local classes = options.num_classes or
    (type(predictions.shape) == "table" and predictions.shape[2])
  if type(classes) ~= "number" or classes % 1 ~= 0 or classes < 1 then
    error(name .. " requires options.num_classes or a static class dimension",
      3)
  end
  local indices = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/indices")
  local one_hot = tf.one_hot(graph, indices, classes, { name = name .. "/one_hot",
    dtype = dtype, indices_dtype = "int32" })
  local losses = categorical_losses(graph, one_hot, predictions, options, name,
    dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SparseCategoricalCrossentropy = Losses.sparse_categorical_crossentropy

function Losses.poisson(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "poisson"
  local dtype = options.dtype or "float32"
  local target = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  local output = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  output = tf.maximum(graph, output, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_predictions", dtype)
  local log_output = tf.log(graph, output, name .. "/log_prediction", dtype)
  local losses = tf.sub(graph, output, tf.mul(graph, target, log_output,
    name .. "/weighted", dtype), name .. "/losses", dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Poisson = Losses.poisson

function Losses.cosine_similarity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "cosine_similarity"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local normalized_target = tf.l2_normalize(graph, target, { -1 },
    name .. "/target_normalized", dtype, options.epsilon or 1e-12)
  local normalized_output = tf.l2_normalize(graph, output, { -1 },
    name .. "/output_normalized", dtype, options.epsilon or 1e-12)
  local product = tf.mul(graph, normalized_target, normalized_output,
    name .. "/product", dtype)
  local similarity = tf.reduce_sum(graph, product, { -1 },
    name .. "/similarity", dtype, false)
  local losses = tf.mul(graph, tf.constant(graph, -1, name .. "/negative_one",
    dtype), similarity, name .. "/losses", dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CosineSimilarity = Losses.cosine_similarity

function Losses.categorical_hinge(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_hinge"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local weighted = tf.mul(graph, target, output, name .. "/weighted", dtype)
  local margin = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    weighted, name .. "/margin", dtype)
  local positive = tf.maximum(graph, margin, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/positive", dtype)
  local losses = tf.reduce_sum(graph, positive, { 1 }, name .. "/losses",
    dtype, false)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CategoricalHinge = Losses.categorical_hinge

function Losses.squared_hinge(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "squared_hinge"
  local dtype = options.dtype or "float32"
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local weighted = tf.mul(graph, target, output, name .. "/weighted", dtype)
  local margin = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    weighted, name .. "/margin", dtype)
  local positive = tf.maximum(graph, margin, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/positive", dtype)
  local squared = tf.square(graph, positive, name .. "/squared", dtype)
  return reduce_elementwise(graph, squared, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SquaredHinge = Losses.squared_hinge

function Losses.huber(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "huber"
  local dtype = options.dtype or "float32"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta ~= delta or delta <= 0 or
      delta == math.huge then
    error(name .. " delta must be finite and positive", 3)
  end
  local target, output = regression_values(graph, labels, predictions, name,
    dtype)
  local difference = tf.sub(graph, target, output, name .. "/difference", dtype)
  local ratio = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", dtype), name .. "/ratio", dtype)
  local root = tf.sqrt(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one", dtype), tf.square(graph, ratio, name .. "/ratio_squared",
    dtype), name .. "/root_argument", dtype), name .. "/root", dtype)
  local losses = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", dtype), tf.sub(graph, root, tf.constant(graph, 1,
    name .. "/root_one", dtype), name .. "/root_minus_one", dtype),
    name .. "/losses", dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Huber = Losses.huber

function Losses.log_loss(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "log_loss"
  local mode = options.mode
  if mode == nil then
    local shape = labels.shape or predictions.shape
    mode = type(shape) == "table" and #shape >= 2 and "categorical" or "binary"
  end
  if mode == "binary" then
    return Losses.binary_crossentropy(graph, labels, predictions, options)
  elseif mode == "categorical" then
    return Losses.categorical_crossentropy(graph, labels, predictions, options)
  end
  error(name .. " mode must be 'binary' or 'categorical'", 3)
end

Losses.LogLoss = Losses.log_loss

local function validate_focal_options(options, name)
  local alpha = options.alpha or 0.25
  local gamma = options.gamma or 2
  if type(alpha) ~= "number" or alpha < 0 or alpha == math.huge then
    error(name .. " alpha must be finite and non-negative", 3)
  end
  if type(gamma) ~= "number" or gamma < 0 or gamma == math.huge then
    error(name .. " gamma must be finite and non-negative", 3)
  end
  return alpha, gamma
end

local function categorical_focal_losses(graph, labels, predictions, options,
    name, dtype)
  local alpha, gamma = validate_focal_options(options, name)
  local target, output, log_probabilities, probabilities
  if options.from_logits == true then
    target = tf.cast(graph, labels, labels.dtype or dtype, dtype,
      name .. "/target")
    log_probabilities = log_softmax(graph, predictions, name, dtype)
    probabilities = tf.exp(graph, log_probabilities,
      name .. "/probabilities", dtype)
  else
    target, output = prepare(graph, labels, predictions, name, dtype)
    probabilities = output
    log_probabilities = tf.log(graph, probabilities,
      name .. "/log_probabilities", dtype)
  end
  local cross_entropy = tf.reduce_sum(graph, tf.mul(graph, target,
    log_probabilities, name .. "/weighted", dtype), { 1 },
    name .. "/cross_entropy", dtype, false)
  cross_entropy = tf.mul(graph, tf.constant(graph, -1,
    name .. "/negative_one", dtype), cross_entropy, name .. "/positive_ce",
    dtype)
  local probability_true = tf.reduce_sum(graph, tf.mul(graph, target,
    probabilities, name .. "/probability_weighted", dtype), { 1 },
    name .. "/probability_true", dtype, false)
  local one_minus = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), probability_true, name .. "/one_minus", dtype)
  local modulating = Ops.pow(graph, one_minus, tf.constant(graph, gamma,
    name .. "/gamma", dtype), name .. "/modulating", dtype)
  local losses = tf.mul(graph, tf.mul(graph, tf.constant(graph, alpha,
    name .. "/alpha", dtype), modulating, name .. "/weighted_modulating",
    dtype), cross_entropy, name .. "/losses", dtype)
  return losses
end

function Losses.categorical_focal_crossentropy(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "categorical_focal_crossentropy"
  local dtype = options.dtype or "float32"
  local losses = categorical_focal_losses(graph, labels, predictions, options,
    name, dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CategoricalFocalCrossentropy = Losses.categorical_focal_crossentropy

function Losses.sparse_categorical_focal_crossentropy(graph, labels,
    predictions, options)
  options = options or {}
  local name = options.name or "sparse_categorical_focal_crossentropy"
  local dtype = options.dtype or "float32"
  local classes = options.num_classes or
    (type(predictions.shape) == "table" and predictions.shape[2])
  if type(classes) ~= "number" or classes % 1 ~= 0 or classes < 1 then
    error(name .. " requires options.num_classes or a static class dimension",
      3)
  end
  local indices = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/indices")
  local one_hot = tf.one_hot(graph, indices, classes,
    { name = name .. "/one_hot", dtype = dtype, indices_dtype = "int32" })
  local losses = categorical_focal_losses(graph, one_hot, predictions,
    options, name, dtype)
  return reduce_elementwise(graph, losses, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SparseCategoricalFocalCrossentropy =
  Losses.sparse_categorical_focal_crossentropy

local function distribution_tensor(graph, value, name, dtype)
  if type(value) == "number" then
    return tf.constant(graph, value, name, dtype)
  end
  return tf.cast(graph, value, value.dtype or dtype, dtype, name)
end

function Losses.gaussian_nll(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "gaussian_nll"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local variance
  if options.log_variance ~= nil then
    variance = tf.exp(graph, distribution_tensor(graph, options.log_variance,
      name .. "/log_variance", dtype), name .. "/variance", dtype)
  else
    variance = distribution_tensor(graph, options.variance or 1,
      name .. "/variance", dtype)
  end
  variance = tf.maximum(graph, variance, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_variance", dtype)
  local difference = tf.sub(graph, labels, predictions, name .. "/difference",
    dtype)
  local quadratic = tf.div(graph, tf.square(graph, difference,
    name .. "/squared", dtype), tf.mul(graph, tf.constant(graph, 2,
    name .. "/two", dtype), variance, name .. "/twice_variance", dtype),
    name .. "/quadratic", dtype)
  local log_term = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    dtype), tf.log(graph, tf.mul(graph, tf.constant(graph, 2 * math.pi,
    name .. "/two_pi", dtype), variance, name .. "/two_pi_variance", dtype),
    name .. "/log_variance", dtype), name .. "/log_term", dtype)
  local values = tf.add(graph, quadratic, log_term, name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.GaussianNLL = Losses.gaussian_nll

function Losses.laplace_nll(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "laplace_nll"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local scale = tf.maximum(graph, distribution_tensor(graph, options.scale or 1,
    name .. "/scale", dtype), tf.constant(graph, 1e-7, name .. "/epsilon",
    dtype), name .. "/safe_scale", dtype)
  local absolute = tf.abs(graph, tf.sub(graph, labels, predictions,
    name .. "/difference", dtype), name .. "/absolute", dtype)
  local ratio = tf.div(graph, absolute, scale, name .. "/ratio", dtype)
  local log_term = tf.log(graph, tf.mul(graph, tf.constant(graph, 2,
    name .. "/two", dtype), scale, name .. "/twice_scale", dtype),
    name .. "/log_term", dtype)
  local values = tf.add(graph, ratio, log_term, name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.LaplaceNLL = Losses.laplace_nll

function Losses.cauchy_nll(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "cauchy_nll"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local scale = tf.maximum(graph, distribution_tensor(graph, options.scale or 1,
    name .. "/scale", dtype), tf.constant(graph, 1e-7, name .. "/epsilon",
    dtype), name .. "/safe_scale", dtype)
  local ratio = tf.div(graph, tf.sub(graph, labels, predictions,
    name .. "/difference", dtype), scale, name .. "/ratio", dtype)
  local values = tf.add(graph, tf.log(graph, tf.constant(graph, math.pi,
    name .. "/pi", dtype), name .. "/log_pi", dtype), tf.log(graph,
    tf.add(graph, tf.constant(graph, 1, name .. "/one", dtype),
      tf.square(graph, ratio, name .. "/squared", dtype),
      name .. "/log_argument", dtype), name .. "/log_term", dtype),
    name .. "/values", dtype)
  values = tf.add(graph, values, tf.log(graph, scale, name .. "/log_scale",
    dtype), name .. "/values_scaled", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CauchyNLL = Losses.cauchy_nll

function Losses.tweedie(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "tweedie"
  local dtype = options.dtype or "float32"
  local power = options.power or 1.5
  if type(power) ~= "number" or power == 1 or power == 2 then
    error(name .. " power must be numeric and different from 1 and 2", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  labels = tf.maximum(graph, labels, tf.constant(graph, 0, name .. "/zero",
    dtype), name .. "/labels_nonnegative", dtype)
  predictions = tf.maximum(graph, predictions, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/predictions_positive", dtype)
  local first = tf.div(graph, tf.pow(graph, labels, tf.constant(graph,
    2 - power, name .. "/two_minus_power", dtype), name .. "/label_power",
    dtype), tf.constant(graph, (1 - power) * (2 - power),
    name .. "/first_denominator", dtype), name .. "/first", dtype)
  local second = tf.div(graph, tf.mul(graph, labels, tf.pow(graph, predictions,
    tf.constant(graph, 1 - power, name .. "/one_minus_power", dtype),
    name .. "/prediction_power", dtype), name .. "/second_numerator", dtype),
    tf.constant(graph, 1 - power, name .. "/second_denominator", dtype),
    name .. "/second", dtype)
  local third = tf.div(graph, tf.pow(graph, predictions, tf.constant(graph,
    2 - power, name .. "/third_power", dtype), name .. "/third_power_value",
    dtype), tf.constant(graph, 2 - power, name .. "/third_denominator", dtype),
    name .. "/third", dtype)
  local values = tf.mul(graph, tf.constant(graph, 2, name .. "/two", dtype),
    tf.add(graph, tf.sub(graph, first, second, name .. "/difference", dtype),
      third, name .. "/combined", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Tweedie = Losses.tweedie

function Losses.gamma(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "gamma"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  labels = tf.maximum(graph, labels, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/labels_positive", dtype)
  predictions = tf.maximum(graph, predictions, tf.constant(graph, 1e-7,
    name .. "/prediction_epsilon", dtype), name .. "/predictions_positive",
    dtype)
  local ratio = tf.div(graph, predictions, labels, name .. "/ratio", dtype)
  local inverse = tf.div(graph, labels, predictions, name .. "/inverse", dtype)
  local values = tf.mul(graph, tf.constant(graph, 2, name .. "/two", dtype),
    tf.sub(graph, tf.add(graph, tf.log(graph, ratio, name .. "/log_ratio",
      dtype), inverse, name .. "/sum", dtype), tf.constant(graph, 1,
      name .. "/one", dtype), name .. "/term", dtype), name .. "/values",
    dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Gamma = Losses.gamma

function Losses.charbonnier(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "charbonnier"
  local dtype = options.dtype or "float32"
  local epsilon = options.epsilon or 1e-3
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local difference = tf.sub(graph, labels, predictions, name .. "/difference",
    dtype)
  local squared = tf.square(graph, difference, name .. "/squared", dtype)
  local values = tf.sqrt(graph, tf.add(graph, squared, tf.constant(graph,
    epsilon * epsilon, name .. "/epsilon_squared", dtype),
    name .. "/regularized", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Charbonnier = Losses.charbonnier

function Losses.ssim(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "ssim"
  local similarity = Image.ssim(graph, labels, predictions,
    { name = name .. "/similarity", max_value = options.max_value,
      dtype = options.dtype })
  local values = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    options.dtype or "float32"), similarity, name .. "/values",
    options.dtype or "float32")
  if options.reduction == nil then return values end
  return reduce_elementwise(graph, values, options, name,
    options.dtype or "float32", "sum_over_batch_size")
end

Losses.SSIM = Losses.ssim

function Losses.psnr(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "psnr"
  local quality = Image.psnr(graph, labels, predictions,
    { name = name .. "/quality", max_value = options.max_value,
      dtype = options.dtype })
  local values = tf.mul(graph, quality, tf.constant(graph, -1,
    name .. "/minus_one", options.dtype or "float32"), name .. "/values",
    options.dtype or "float32")
  if options.reduction == nil then return values end
  return reduce_elementwise(graph, values, options, name,
    options.dtype or "float32", "sum_over_batch_size")
end

Losses.PSNR = Losses.psnr

local function adjacent_difference(graph, input, shape, name, dtype)
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  local count = shape[1] * shape[2] * shape[3] * shape[4]
  local flat = Ops.flatten(graph, input, name .. "/adjacent_flat", dtype)
  local first = tf.slice(graph, flat, { 0 }, { count - 1 }, name .. "/first",
    dtype)
  local second = tf.slice(graph, flat, { 1 }, { count - 1 }, name .. "/second",
    dtype)
  return tf.abs(graph, tf.sub(graph, first, second, name .. "/difference",
    dtype), name .. "/absolute", dtype)
end

function Losses.total_variation(graph, predictions, options)
  options = options or {}
  local name = options.name or "total_variation"
  local dtype = options.dtype or predictions.dtype or "float32"
  local values = adjacent_difference(graph, predictions, options.input_shape,
    name, dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.TotalVariation = Losses.total_variation

function Losses.gradient_difference(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "gradient_difference"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local target_gradient = adjacent_difference(graph, labels,
    options.input_shape, name .. "/target", dtype)
  local prediction_gradient = adjacent_difference(graph, predictions,
    options.input_shape, name .. "/prediction", dtype)
  local values = tf.abs(graph, tf.sub(graph, target_gradient,
    prediction_gradient, name .. "/difference", dtype), name .. "/values",
    dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.GradientDifference = Losses.gradient_difference

local function iou_components(graph, labels, predictions, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local true_boxes = Ops.split(graph, labels, 4, -1, name .. "/true_boxes",
    dtype)
  local pred_boxes = Ops.split(graph, predictions, 4, -1,
    name .. "/pred_boxes", dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local function ordered(boxes, prefix)
    local x1 = Ops.minimum(graph, boxes[1], boxes[3], prefix .. "/x1", dtype)
    local y1 = Ops.minimum(graph, boxes[2], boxes[4], prefix .. "/y1", dtype)
    local x2 = Ops.maximum(graph, boxes[1], boxes[3], prefix .. "/x2", dtype)
    local y2 = Ops.maximum(graph, boxes[2], boxes[4], prefix .. "/y2", dtype)
    return x1, y1, x2, y2
  end
  local tx1, ty1, tx2, ty2 = ordered(true_boxes, name .. "/true")
  local px1, py1, px2, py2 = ordered(pred_boxes, name .. "/pred")
  local true_width = tf.sub(graph, tx2, tx1, name .. "/true_width", dtype)
  local true_height = tf.sub(graph, ty2, ty1, name .. "/true_height", dtype)
  local pred_width = tf.sub(graph, px2, px1, name .. "/pred_width", dtype)
  local pred_height = tf.sub(graph, py2, py1, name .. "/pred_height", dtype)
  local true_area = tf.mul(graph, true_width, true_height,
    name .. "/true_area", dtype)
  local pred_area = tf.mul(graph, pred_width, pred_height,
    name .. "/pred_area", dtype)
  local intersection_width = Ops.maximum(graph, tf.sub(graph, Ops.minimum(graph,
    tx2, px2, name .. "/intersect_x2", dtype), Ops.maximum(graph, tx1, px1,
    name .. "/intersect_x1", dtype), name .. "/intersect_width_raw", dtype),
    zero, name .. "/intersect_width", dtype)
  local intersection_height = Ops.maximum(graph, tf.sub(graph, Ops.minimum(graph,
    ty2, py2, name .. "/intersect_y2", dtype), Ops.maximum(graph, ty1, py1,
    name .. "/intersect_y1", dtype), name .. "/intersect_height_raw", dtype),
    zero, name .. "/intersect_height", dtype)
  local intersection = tf.mul(graph, intersection_width, intersection_height,
    name .. "/intersection", dtype)
  local union = tf.sub(graph, tf.add(graph, true_area, pred_area,
    name .. "/area_sum", dtype), intersection, name .. "/union", dtype)
  union = tf.maximum(graph, union, tf.constant(graph, 1e-7,
    name .. "/union_epsilon", dtype), name .. "/safe_union", dtype)
  local iou = tf.div(graph, intersection, union, name .. "/iou", dtype)
  local true_center_x = tf.div(graph, tf.add(graph, tx1, tx2,
    name .. "/true_center_x_sum", dtype), tf.constant(graph, 2,
    name .. "/two_x", dtype), name .. "/true_center_x", dtype)
  local true_center_y = tf.div(graph, tf.add(graph, ty1, ty2,
    name .. "/true_center_y_sum", dtype), tf.constant(graph, 2,
    name .. "/two_y", dtype), name .. "/true_center_y", dtype)
  local pred_center_x = tf.div(graph, tf.add(graph, px1, px2,
    name .. "/pred_center_x_sum", dtype), tf.constant(graph, 2,
    name .. "/two_pred_x", dtype), name .. "/pred_center_x", dtype)
  local pred_center_y = tf.div(graph, tf.add(graph, py1, py2,
    name .. "/pred_center_y_sum", dtype), tf.constant(graph, 2,
    name .. "/two_pred_y", dtype), name .. "/pred_center_y", dtype)
  local center_distance = tf.add(graph, tf.square(graph, tf.sub(graph,
    true_center_x, pred_center_x, name .. "/center_x_difference", dtype),
    name .. "/center_x_squared", dtype), tf.square(graph, tf.sub(graph,
      true_center_y, pred_center_y, name .. "/center_y_difference", dtype),
    name .. "/center_y_squared", dtype), name .. "/center_distance", dtype)
  local enclose_width = tf.sub(graph, Ops.maximum(graph, tx2, px2,
    name .. "/enclose_x2", dtype), Ops.minimum(graph, tx1, px1,
    name .. "/enclose_x1", dtype), name .. "/enclose_width", dtype)
  local enclose_height = tf.sub(graph, Ops.maximum(graph, ty2, py2,
    name .. "/enclose_y2", dtype), Ops.minimum(graph, ty1, py1,
    name .. "/enclose_y1", dtype), name .. "/enclose_height", dtype)
  local diagonal = tf.add(graph, tf.square(graph, enclose_width,
    name .. "/enclose_width_squared", dtype), tf.square(graph, enclose_height,
    name .. "/enclose_height_squared", dtype), name .. "/diagonal", dtype)
  diagonal = tf.maximum(graph, diagonal, tf.constant(graph, 1e-7,
    name .. "/diagonal_epsilon", dtype), name .. "/safe_diagonal", dtype)
  return { iou = iou, center_distance = center_distance, diagonal = diagonal,
    true_width = true_width, true_height = true_height,
    pred_width = pred_width, pred_height = pred_height,
    enclose_width = enclose_width, enclose_height = enclose_height }
end

local function atan(graph, input, name, dtype)
  local desc = graph:new_operation("Atan", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

function Losses.iou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "iou_loss"
  local dtype = options.dtype or "float32"
  local values = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    iou_components(graph, labels, predictions, name, dtype).iou,
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.IOU = Losses.iou

function Losses.alpha_iou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "alpha_iou_loss"
  local dtype = options.dtype or "float32"
  local alpha = options.alpha or 1
  if type(alpha) ~= "number" or alpha <= 0 then
    error(name .. " alpha must be positive", 3)
  end
  local iou = iou_components(graph, labels, predictions, name, dtype).iou
  local powered = tf.pow(graph, iou, tf.constant(graph, alpha,
    name .. "/alpha", dtype), name .. "/powered", dtype)
  local values = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    powered, name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.AlphaIOU = Losses.alpha_iou

function Losses.diou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "diou_loss"
  local dtype = options.dtype or "float32"
  local parts = iou_components(graph, labels, predictions, name, dtype)
  local distance = tf.div(graph, parts.center_distance, parts.diagonal,
    name .. "/distance_penalty", dtype)
  local values = tf.add(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), parts.iou, name .. "/iou_term", dtype), distance,
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.DIOU = Losses.diou

function Losses.ciou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "ciou_loss"
  local dtype = options.dtype or "float32"
  local parts = iou_components(graph, labels, predictions, name, dtype)
  local true_ratio = atan(graph, tf.div(graph, parts.true_width,
    tf.maximum(graph, parts.true_height, tf.constant(graph, 1e-7,
      name .. "/height_epsilon", dtype), name .. "/safe_true_height", dtype),
    name .. "/true_ratio", dtype), name .. "/true_angle", dtype)
  local pred_ratio = atan(graph, tf.div(graph, parts.pred_width,
    tf.maximum(graph, parts.pred_height, tf.constant(graph, 1e-7,
      name .. "/pred_epsilon", dtype), name .. "/safe_pred_height", dtype),
    name .. "/pred_ratio", dtype), name .. "/pred_angle", dtype)
  local ratio_penalty = tf.mul(graph, tf.constant(graph, 4 / (math.pi * math.pi),
    name .. "/four_over_pi_squared", dtype), tf.square(graph, tf.sub(graph,
      true_ratio, pred_ratio, name .. "/angle_difference", dtype),
    name .. "/angle_squared", dtype), name .. "/ratio_penalty", dtype)
  local one_minus_iou = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_minus_iou_one", dtype), parts.iou,
    name .. "/one_minus_iou", dtype)
  local alpha_denominator = tf.add(graph, one_minus_iou, ratio_penalty,
    name .. "/alpha_sum", dtype)
  alpha_denominator = tf.add(graph, alpha_denominator, tf.constant(graph,
    1e-7, name .. "/alpha_epsilon", dtype), name .. "/alpha_denominator",
    dtype)
  local alpha = tf.div(graph, ratio_penalty, alpha_denominator,
    name .. "/alpha", dtype)
  local distance = tf.div(graph, parts.center_distance, parts.diagonal,
    name .. "/distance_penalty", dtype)
  local values = tf.add(graph, tf.add(graph, one_minus_iou, distance,
    name .. "/base", dtype), tf.mul(graph, alpha, ratio_penalty,
    name .. "/aspect_penalty", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.CIOU = Losses.ciou

function Losses.eiou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "eiou_loss"
  local dtype = options.dtype or "float32"
  local parts = iou_components(graph, labels, predictions, name, dtype)
  local distance = tf.div(graph, parts.center_distance, parts.diagonal,
    name .. "/distance_penalty", dtype)
  local width_penalty = tf.div(graph, tf.square(graph, tf.sub(graph,
    parts.true_width, parts.pred_width, name .. "/width_difference", dtype),
    name .. "/width_squared", dtype), tf.maximum(graph, tf.square(graph,
      parts.enclose_width, name .. "/width_enclose_squared", dtype),
    tf.constant(graph, 1e-7, name .. "/width_epsilon", dtype),
    name .. "/safe_width", dtype), name .. "/width_penalty", dtype)
  local height_penalty = tf.div(graph, tf.square(graph, tf.sub(graph,
    parts.true_height, parts.pred_height, name .. "/height_difference", dtype),
    name .. "/height_squared", dtype), tf.maximum(graph, tf.square(graph,
      parts.enclose_height, name .. "/height_enclose_squared", dtype),
    tf.constant(graph, 1e-7, name .. "/height_epsilon", dtype),
    name .. "/safe_height", dtype), name .. "/height_penalty", dtype)
  local values = tf.add(graph, tf.add(graph, tf.add(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one", dtype), parts.iou,
    name .. "/iou_term", dtype), distance, name .. "/distance_sum", dtype),
    width_penalty, name .. "/width_sum", dtype), height_penalty,
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.EIOU = Losses.eiou

local function mask_values(graph, labels, predictions, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local intersection = Ops.sum_all(graph, tf.mul(graph, labels, predictions,
    name .. "/intersection_product", dtype), name .. "/intersection", dtype)
  local label_sum = Ops.sum_all(graph, labels, name .. "/label_sum", dtype)
  local prediction_sum = Ops.sum_all(graph, predictions,
    name .. "/prediction_sum", dtype)
  local false_positive = Ops.sum_all(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_fp", dtype), labels,
    name .. "/label_negative", dtype), predictions,
    name .. "/false_positive_product", dtype), name .. "/false_positive",
    dtype)
  local false_negative = Ops.sum_all(graph, tf.mul(graph, labels, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_fn", dtype), predictions,
    name .. "/prediction_negative", dtype), name .. "/false_negative_product",
    dtype), name .. "/false_negative", dtype)
  local true_negative = Ops.sum_all(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_tn", dtype), labels,
    name .. "/label_negative_tn", dtype), tf.sub(graph, tf.constant(graph, 1,
      name .. "/one_tn_prediction", dtype), predictions,
    name .. "/prediction_negative_tn", dtype), name .. "/true_negative_product",
    dtype), name .. "/true_negative", dtype)
  return { intersection = intersection, label_sum = label_sum,
    prediction_sum = prediction_sum, false_positive = false_positive,
    false_negative = false_negative, true_negative = true_negative }
end

function Losses.jaccard(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "jaccard_loss"
  local dtype = options.dtype or "float32"
  local parts = mask_values(graph, labels, predictions, name, dtype)
  local union = tf.sub(graph, tf.add(graph, parts.label_sum,
    parts.prediction_sum, name .. "/sum", dtype), parts.intersection,
    name .. "/union", dtype)
  union = tf.maximum(graph, union, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_union", dtype)
  local intersection = tf.maximum(graph, parts.intersection,
    tf.constant(graph, 0, name .. "/zero", dtype), name .. "/safe_intersection",
    dtype)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    tf.div(graph, intersection, union, name .. "/iou", dtype), name,
    dtype)
end

Losses.Jaccard = Losses.jaccard

function Losses.focal_tversky(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "focal_tversky"
  local dtype = options.dtype or "float32"
  local alpha = options.alpha or 0.7
  local beta = options.beta or 0.3
  local gamma = options.gamma or 0.75
  local parts = mask_values(graph, labels, predictions, name, dtype)
  local numerator = tf.add(graph, parts.intersection, tf.constant(graph,
    1e-7, name .. "/numerator_epsilon", dtype), name .. "/numerator", dtype)
  local denominator = tf.add(graph, numerator, tf.add(graph, tf.mul(graph,
    tf.constant(graph, alpha, name .. "/alpha", dtype), parts.false_positive,
    name .. "/alpha_fp", dtype), tf.mul(graph, tf.constant(graph, beta,
      name .. "/beta", dtype), parts.false_negative, name .. "/beta_fn", dtype),
    name .. "/denominator_errors", dtype), name .. "/denominator", dtype)
  local score = tf.div(graph, numerator, denominator, name .. "/score", dtype)
  local one_minus = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    score, name .. "/one_minus", dtype)
  return tf.pow(graph, one_minus, tf.constant(graph, gamma, name .. "/gamma",
    dtype), name, dtype)
end

Losses.FocalTversky = Losses.focal_tversky

function Losses.sensitivity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "sensitivity_loss"
  local dtype = options.dtype or "float32"
  local parts = mask_values(graph, labels, predictions, name, dtype)
  local actual = tf.add(graph, parts.intersection, parts.false_negative,
    name .. "/actual", dtype)
  actual = tf.maximum(graph, actual, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_actual", dtype)
  local recall = tf.div(graph, parts.intersection, actual, name .. "/recall",
    dtype)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype), recall,
    name, dtype)
end

Losses.Sensitivity = Losses.sensitivity

function Losses.specificity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "specificity_loss"
  local dtype = options.dtype or "float32"
  local parts = mask_values(graph, labels, predictions, name, dtype)
  local negative = tf.add(graph, parts.true_negative, parts.false_positive,
    name .. "/negative", dtype)
  negative = tf.maximum(graph, negative, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_negative", dtype)
  local specificity = tf.div(graph, parts.true_negative, negative,
    name .. "/specificity", dtype)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    specificity, name, dtype)
end

Losses.Specificity = Losses.specificity

function Losses.balanced_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "balanced_crossentropy"
  local dtype = options.dtype or "float32"
  local weights = options.weights or { 1, 1 }
  if type(weights) ~= "table" or #weights ~= 2 then
    error(name .. " weights must be {negative, positive}", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.clip_by_value(graph, predictions, 1e-7, 1 - 1e-7,
    name .. "/clipped", dtype)
  local positive = tf.mul(graph, tf.mul(graph, labels, tf.constant(graph,
    weights[2], name .. "/positive_weight", dtype), name .. "/positive_weighted",
    dtype), tf.log(graph, predictions, name .. "/positive_log", dtype),
    name .. "/positive", dtype)
  local negative = tf.mul(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one", dtype), labels,
    name .. "/negative_labels", dtype), tf.constant(graph, weights[1],
    name .. "/negative_weight", dtype), name .. "/negative_weighted", dtype),
    tf.log(graph, tf.sub(graph, tf.constant(graph, 1, name .. "/one_log", dtype),
      predictions, name .. "/negative_probability", dtype),
    name .. "/negative_log", dtype), name .. "/negative", dtype)
  local values = tf.mul(graph, tf.add(graph, positive, negative,
    name .. "/combined", dtype), tf.constant(graph, -1, name .. "/minus_one",
    dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.BalancedCrossentropy = Losses.balanced_crossentropy

function Losses.label_smoothed_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "label_smoothed_crossentropy"
  local dtype = options.dtype or "float32"
  local smoothing = options.smoothing or options.label_smoothing or 0.1
  if type(smoothing) ~= "number" or smoothing < 0 or smoothing >= 1 then
    error(name .. " smoothing must be in [0, 1)", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local classes = shape[2]
  local log_probabilities = tf.nn.log_softmax(graph, predictions,
    name .. "/log_probabilities", dtype)
  local uniform = tf.constant(graph, smoothing / classes,
    name .. "/uniform", dtype)
  local smoothed = tf.add(graph, tf.mul(graph, labels, tf.constant(graph,
    1 - smoothing, name .. "/one_minus_smoothing", dtype),
    name .. "/labels_scaled", dtype), uniform, name .. "/smoothed", dtype)
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, smoothed,
    log_probabilities, name .. "/product", dtype), { 1 },
    name .. "/sum", dtype, false), tf.constant(graph, -1,
    name .. "/minus_one", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.LabelSmoothedCrossentropy = Losses.label_smoothed_crossentropy

function Losses.sparse_label_smoothed_crossentropy(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "sparse_label_smoothed_crossentropy"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local targets = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/targets")
  local one_hot = tf.one_hot(graph, targets, shape[2],
    { name = name .. "/one_hot", dtype = dtype })
  return Losses.label_smoothed_crossentropy(graph, one_hot, predictions,
    { input_shape = shape, smoothing = options.smoothing,
      label_smoothing = options.label_smoothing, reduction = options.reduction,
      name = name, dtype = dtype })
end

Losses.SparseLabelSmoothedCrossentropy =
  Losses.sparse_label_smoothed_crossentropy

local function robust_values(graph, labels, predictions, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  return tf.sub(graph, labels, predictions, name .. "/residual", dtype)
end

local function robust_scale(options, name)
  local scale = options.c or options.scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error(name .. " scale must be positive", 3)
  end
  return scale
end

local function cosine(graph, input, name, dtype)
  local desc = graph:new_operation("Cos", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

function Losses.tukey_biweight(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "tukey_biweight"
  local dtype = options.dtype or "float32"
  local scale = robust_scale(options, name)
  local residual = robust_values(graph, labels, predictions, name, dtype)
  local ratio = tf.div(graph, residual, tf.constant(graph, scale,
    name .. "/scale", dtype), name .. "/ratio", dtype)
  local squared = tf.square(graph, ratio, name .. "/squared", dtype)
  local inside = tf.mul(graph, tf.constant(graph, scale * scale / 6,
    name .. "/scale_factor", dtype), tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), tf.pow(graph, tf.sub(graph, tf.constant(graph, 1,
      name .. "/one_cube", dtype), squared, name .. "/one_minus_squared",
    dtype), tf.constant(graph, 3, name .. "/three", dtype),
    name .. "/cube", dtype), name .. "/inside", dtype), name .. "/products",
    dtype)
  local outside = tf.constant(graph, scale * scale / 6,
    name .. "/outside", dtype)
  local condition = tf.less_equal(graph, tf.abs(graph, residual,
    name .. "/absolute", dtype), tf.constant(graph, scale,
    name .. "/threshold", dtype), name .. "/within", dtype)
  local values = tf.where(graph, condition, inside, outside,
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.TukeyBiweight = Losses.tukey_biweight

function Losses.andrews_wave(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "andrews_wave"
  local dtype = options.dtype or "float32"
  local scale = robust_scale(options, name)
  local residual = robust_values(graph, labels, predictions, name, dtype)
  local threshold = scale * math.pi
  local angle = tf.div(graph, tf.mul(graph, residual, tf.constant(graph,
    math.pi, name .. "/pi", dtype), name .. "/pi_residual", dtype),
    tf.constant(graph, scale, name .. "/scale", dtype), name .. "/angle", dtype)
  local inside = tf.mul(graph, tf.constant(graph, scale * scale /
    (math.pi * math.pi), name .. "/scale_factor", dtype), tf.sub(graph,
    tf.constant(graph, 1, name .. "/one", dtype), cosine(graph, angle,
      name .. "/cosine", dtype), name .. "/inside", dtype),
    name .. "/products", dtype)
  local outside = tf.constant(graph, 2 * scale * scale / (math.pi * math.pi),
    name .. "/outside", dtype)
  local condition = tf.less_equal(graph, tf.abs(graph, residual,
    name .. "/absolute", dtype), tf.constant(graph, threshold,
    name .. "/threshold", dtype), name .. "/within", dtype)
  local values = tf.where(graph, condition, inside, outside,
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.AndrewsWave = Losses.andrews_wave

function Losses.fair(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "fair"
  local dtype = options.dtype or "float32"
  local scale = robust_scale(options, name)
  local residual = robust_values(graph, labels, predictions, name, dtype)
  local ratio = tf.div(graph, tf.abs(graph, residual, name .. "/absolute",
    dtype), tf.constant(graph, scale, name .. "/scale", dtype),
    name .. "/ratio", dtype)
  local values = tf.mul(graph, tf.constant(graph, scale * scale,
    name .. "/scale_squared", dtype), tf.sub(graph, ratio, tf.log(graph,
    tf.add(graph, tf.constant(graph, 1, name .. "/one", dtype), ratio,
      name .. "/log_argument", dtype), name .. "/log", dtype),
    name .. "/values", dtype), name .. "/scaled", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Fair = Losses.fair

function Losses.cauchy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "cauchy_loss"
  local dtype = options.dtype or "float32"
  local scale = robust_scale(options, name)
  local residual = robust_values(graph, labels, predictions, name, dtype)
  local ratio = tf.div(graph, residual, tf.constant(graph, scale,
    name .. "/scale", dtype), name .. "/ratio", dtype)
  local values = tf.mul(graph, tf.constant(graph, scale * scale / 2,
    name .. "/scale_factor", dtype), tf.log(graph, tf.add(graph,
    tf.constant(graph, 1, name .. "/one", dtype), tf.square(graph, ratio,
      name .. "/squared", dtype), name .. "/log_argument", dtype),
    name .. "/log", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Cauchy = Losses.cauchy

function Losses.geman_mcclure(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "geman_mcclure"
  local dtype = options.dtype or "float32"
  local scale = robust_scale(options, name)
  local residual = robust_values(graph, labels, predictions, name, dtype)
  local squared = tf.square(graph, residual, name .. "/squared", dtype)
  local numerator = tf.mul(graph, tf.constant(graph, scale * scale / 2,
    name .. "/scale_factor", dtype), squared, name .. "/numerator", dtype)
  local denominator = tf.add(graph, squared, tf.constant(graph, scale * scale,
    name .. "/scale_squared", dtype), name .. "/denominator", dtype)
  local values = tf.div(graph, numerator, denominator, name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.GemanMcClure = Losses.geman_mcclure

function Losses.ctc(graph, inputs, labels_indices, labels_values,
    sequence_length, options)
  options = options or {}
  local name = options.name or "ctc"
  local dtype = options.dtype or inputs.dtype or "float32"
  local desc = graph:new_operation("CTCLoss", name)
  desc:add_input(inputs)
  desc:add_input(labels_indices)
  desc:add_input(labels_values)
  desc:add_input(sequence_length)
  desc:set_bool("preprocess_collapse_repeated",
    options.preprocess_collapse_repeated == true)
  desc:set_bool("ctc_merge_repeated", options.ctc_merge_repeated ~= false)
  desc:set_bool("ignore_longer_outputs_than_inputs",
    options.ignore_longer_outputs_than_inputs == true)
  local result = desc:finish()
  local loss = { oper = result.oper, index = 0, name = name .. ":0",
    dtype = dtype }
  local gradient = { oper = result.oper, index = 1, name = name .. ":1",
    dtype = dtype }
  return { loss = loss, gradient = gradient }
end

Losses.CTC = Losses.ctc

function Losses.distillation(graph, teacher, student, options)
  options = options or {}
  local name = options.name or "distillation"
  local dtype = options.dtype or "float32"
  local temperature = options.temperature or 1
  if type(temperature) ~= "number" or temperature <= 0 then
    error(name .. " temperature must be positive", 3)
  end
  teacher = tf.cast(graph, teacher, teacher.dtype or dtype, dtype,
    name .. "/teacher")
  student = tf.cast(graph, student, student.dtype or dtype, dtype,
    name .. "/student")
  local scaled_teacher = tf.div(graph, teacher, tf.constant(graph, temperature,
    name .. "/temperature", dtype), name .. "/scaled_teacher", dtype)
  local scaled_student = tf.div(graph, student, tf.constant(graph, temperature,
    name .. "/temperature_student", dtype), name .. "/scaled_student", dtype)
  local teacher_probabilities = tf.nn.softmax(graph, scaled_teacher,
    name .. "/teacher_probabilities", dtype)
  local teacher_log = tf.nn.log_softmax(graph, scaled_teacher,
    name .. "/teacher_log", dtype)
  local student_log = tf.nn.log_softmax(graph, scaled_student,
    name .. "/student_log", dtype)
  local divergence = tf.reduce_sum(graph, tf.mul(graph, teacher_probabilities,
    tf.sub(graph, teacher_log, student_log, name .. "/log_difference", dtype),
    name .. "/products", dtype), { 1 }, name .. "/divergence", dtype, false)
  local values = tf.mul(graph, divergence, tf.constant(graph,
    temperature * temperature, name .. "/temperature_squared", dtype),
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.Distillation = Losses.distillation

function Losses.soft_target_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "soft_target_crossentropy"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local log_probabilities = tf.nn.log_softmax(graph, predictions,
    name .. "/log_probabilities", dtype)
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, labels,
    log_probabilities, name .. "/products", dtype), { 1 },
    name .. "/sum", dtype, false), tf.constant(graph, -1,
    name .. "/minus_one", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SoftTargetCrossentropy = Losses.soft_target_crossentropy

function Losses.feature_distillation(graph, teacher, student, options)
  options = options or {}
  local name = options.name or "feature_distillation"
  local dtype = options.dtype or "float32"
  teacher = tf.cast(graph, teacher, teacher.dtype or dtype, dtype,
    name .. "/teacher")
  student = tf.cast(graph, student, student.dtype or dtype, dtype,
    name .. "/student")
  if teacher.shape ~= nil and student.shape ~= nil and
      #teacher.shape ~= #student.shape then
    error(name .. " teacher and student shapes must match", 3)
  end
  local difference = tf.sub(graph, teacher, student, name .. "/difference",
    dtype)
  return tf.reduce_mean(graph, Ops.flatten(graph, tf.square(graph, difference,
    name .. "/squared", dtype), name .. "/flat", dtype), { 0 }, name, dtype,
    false)
end

Losses.FeatureDistillation = Losses.feature_distillation

local function attention_map(graph, input, shape, name, dtype)
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  local flattened = tf.reshape(graph, input, { shape[1], shape[2] * shape[3],
    shape[4] }, name .. "/flattened", dtype)
  local energy = tf.square(graph, flattened, name .. "/energy", dtype)
  local total = tf.reduce_sum(graph, energy, { 1 }, name .. "/total", dtype,
    true)
  total = tf.maximum(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_total", dtype)
  return tf.div(graph, energy, total, name .. "/attention", dtype)
end

function Losses.attention_transfer(graph, teacher, student, options)
  options = options or {}
  local name = options.name or "attention_transfer"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or teacher.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires options.input_shape", 3)
  end
  teacher = tf.cast(graph, teacher, teacher.dtype or dtype, dtype,
    name .. "/teacher")
  student = tf.cast(graph, student, student.dtype or dtype, dtype,
    name .. "/student")
  local teacher_map = attention_map(graph, teacher, shape,
    name .. "/teacher_map", dtype)
  local student_map = attention_map(graph, student, shape,
    name .. "/student_map", dtype)
  local difference = tf.sub(graph, teacher_map, student_map,
    name .. "/difference", dtype)
  return tf.reduce_mean(graph, Ops.flatten(graph, tf.square(graph, difference,
    name .. "/squared", dtype), name .. "/flat", dtype), { 0 }, name, dtype,
    false)
end

Losses.AttentionTransfer = Losses.attention_transfer

local function pairwise_distances(graph, input, name, dtype)
  local column = tf.expand_dims(graph, input, 1, name .. "/column", dtype)
  local row = tf.expand_dims(graph, input, 0, name .. "/row", dtype)
  local difference = tf.sub(graph, column, row, name .. "/difference", dtype)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", dtype), { 2 }, name .. "/squared_sum", dtype, false),
    name .. "/distances", dtype)
end

function Losses.relational_distillation(graph, teacher, student, options)
  options = options or {}
  local name = options.name or "relational_distillation"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or teacher.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  teacher = tf.reshape(graph, tf.cast(graph, teacher, teacher.dtype or dtype,
    dtype, name .. "/teacher"), shape, name .. "/teacher_reshaped", dtype)
  student = tf.reshape(graph, tf.cast(graph, student, student.dtype or dtype,
    dtype, name .. "/student"), shape, name .. "/student_reshaped", dtype)
  local teacher_distances = pairwise_distances(graph, teacher,
    name .. "/teacher", dtype)
  local student_distances = pairwise_distances(graph, student,
    name .. "/student", dtype)
  local difference = tf.sub(graph, teacher_distances, student_distances,
    name .. "/difference", dtype)
  return tf.reduce_mean(graph, Ops.flatten(graph, tf.square(graph, difference,
    name .. "/squared", dtype), name .. "/flat", dtype), { 0 }, name, dtype,
    false)
end

Losses.RelationalDistillation = Losses.relational_distillation

local function categorical_counts(graph, labels, predictions, options, name)
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, labels, predictions,
    name .. "/true_positive_product", "float32"), { 0 },
    name .. "/true_positive", "float32", false)
  local false_positive = tf.reduce_sum(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_fp", "float32"), labels,
    name .. "/label_negative", "float32"), predictions,
    name .. "/false_positive_product", "float32"), { 0 },
    name .. "/false_positive", "float32", false)
  local false_negative = tf.reduce_sum(graph, tf.mul(graph, labels, tf.sub(
    graph, tf.constant(graph, 1, name .. "/one_fn", "float32"), predictions,
    name .. "/prediction_negative", "float32"), name .. "/false_negative_product",
    "float32"), { 0 }, name .. "/false_negative", "float32", false)
  return true_positive, false_positive, false_negative
end

local function categorical_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Losses.categorical_dice(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_dice"
  local true_positive, false_positive, false_negative = categorical_counts(
    graph, labels, predictions, options, name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), true_positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/denominator",
    "float32")
  local dice = categorical_ratio(graph, numerator, denominator,
    name .. "/per_class")
  local mean = tf.reduce_mean(graph, dice, { 0 }, name .. "/mean", "float32",
    false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    mean, name, "float32")
end

Losses.CategoricalDice = Losses.categorical_dice

function Losses.categorical_jaccard(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_jaccard"
  local true_positive, false_positive, false_negative = categorical_counts(
    graph, labels, predictions, options, name)
  local union = tf.add(graph, true_positive, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/union", "float32")
  local iou = categorical_ratio(graph, true_positive, union,
    name .. "/per_class")
  local mean = tf.reduce_mean(graph, iou, { 0 }, name .. "/mean", "float32",
    false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    mean, name, "float32")
end

Losses.CategoricalJaccard = Losses.categorical_jaccard

function Losses.categorical_tversky(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_tversky"
  local alpha = options.alpha or 0.7
  local beta = options.beta or 0.3
  local true_positive, false_positive, false_negative = categorical_counts(
    graph, labels, predictions, options, name)
  local numerator = tf.add(graph, true_positive, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, tf.mul(graph,
    tf.constant(graph, alpha, name .. "/alpha", "float32"), false_positive,
    name .. "/alpha_fp", "float32"), tf.mul(graph, tf.constant(graph, beta,
      name .. "/beta", "float32"), false_negative, name .. "/beta_fn", "float32"),
    name .. "/denominator_errors", "float32"), name .. "/denominator", "float32")
  local tversky = categorical_ratio(graph, numerator, denominator,
    name .. "/per_class")
  local mean = tf.reduce_mean(graph, tversky, { 0 }, name .. "/mean", "float32",
    false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    mean, name, "float32")
end

Losses.CategoricalTversky = Losses.categorical_tversky

function Losses.categorical_focal_tversky(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_focal_tversky"
  local gamma = options.gamma or 0.75
  local alpha = options.alpha or 0.7
  local beta = options.beta or 0.3
  local true_positive, false_positive, false_negative = categorical_counts(
    graph, labels, predictions, options, name)
  local numerator = tf.add(graph, true_positive, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, tf.mul(graph,
    tf.constant(graph, alpha, name .. "/alpha", "float32"), false_positive,
    name .. "/alpha_fp", "float32"), tf.mul(graph, tf.constant(graph, beta,
      name .. "/beta", "float32"), false_negative, name .. "/beta_fn", "float32"),
    name .. "/denominator_errors", "float32"), name .. "/denominator", "float32")
  local tversky = categorical_ratio(graph, numerator, denominator,
    name .. "/per_class")
  local powered = tf.pow(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), tversky, name .. "/one_minus", "float32"),
    tf.constant(graph, gamma, name .. "/gamma", "float32"),
    name .. "/powered", "float32")
  return tf.reduce_mean(graph, powered, { 0 }, name, "float32", false)
end

Losses.CategoricalFocalTversky = Losses.categorical_focal_tversky

function Losses.categorical_sensitivity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_sensitivity"
  local true_positive, _, false_negative = categorical_counts(graph, labels,
    predictions, options, name)
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual", "float32")
  local recall = categorical_ratio(graph, true_positive, actual,
    name .. "/per_class")
  local mean = tf.reduce_mean(graph, recall, { 0 }, name .. "/mean", "float32",
    false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    mean, name, "float32")
end

Losses.CategoricalSensitivity = Losses.categorical_sensitivity

local function pairwise_scores(graph, positive, negative, name, dtype)
  positive = tf.cast(graph, positive, positive.dtype or dtype, dtype,
    name .. "/positive")
  negative = tf.cast(graph, negative, negative.dtype or dtype, dtype,
    name .. "/negative")
  return tf.sub(graph, positive, negative, name .. "/difference", dtype)
end

function Losses.bpr(graph, positive, negative, options)
  options = options or {}
  local name = options.name or "bpr"
  local dtype = options.dtype or "float32"
  local difference = pairwise_scores(graph, positive, negative, name, dtype)
  local sigmoid = tf.nn.sigmoid(graph, difference, name .. "/sigmoid", dtype)
  sigmoid = tf.maximum(graph, sigmoid, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_sigmoid", dtype)
  local values = tf.mul(graph, tf.log(graph, sigmoid, name .. "/log", dtype),
    tf.constant(graph, -1, name .. "/minus_one", dtype), name .. "/values",
    dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.BPR = Losses.bpr

function Losses.hinge_rank(graph, positive, negative, options)
  options = options or {}
  local name = options.name or "hinge_rank"
  local dtype = options.dtype or "float32"
  local margin = options.margin or 1
  local difference = pairwise_scores(graph, positive, negative, name, dtype)
  local values = tf.maximum(graph, tf.sub(graph, tf.constant(graph, margin,
    name .. "/margin", dtype), difference, name .. "/margin_difference", dtype),
    tf.constant(graph, 0, name .. "/zero", dtype), name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.HingeRank = Losses.hinge_rank

function Losses.ranknet(graph, positive, negative, options)
  options = options or {}
  local name = options.name or "ranknet"
  local dtype = options.dtype or "float32"
  local difference = pairwise_scores(graph, positive, negative, name, dtype)
  local exponential = tf.exp(graph, tf.mul(graph, difference,
    tf.constant(graph, -1, name .. "/minus_one", dtype),
    name .. "/negative_difference", dtype), name .. "/exponential", dtype)
  local values = tf.log(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one", dtype), exponential, name .. "/log_argument", dtype),
    name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.RankNet = Losses.ranknet

local function listwise_values(graph, labels, scores, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  scores = tf.cast(graph, scores, scores.dtype or dtype, dtype,
    name .. "/scores")
  local log_probabilities = tf.nn.log_softmax(graph, scores,
    name .. "/log_probabilities", dtype)
  local weighted = tf.reduce_sum(graph, tf.mul(graph, labels, log_probabilities,
    name .. "/products", dtype), { 1 }, name .. "/weighted", dtype, false)
  local totals = tf.reduce_sum(graph, labels, { 1 }, name .. "/totals", dtype,
    false)
  totals = tf.maximum(graph, totals, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_totals", dtype)
  return tf.div(graph, weighted, totals, name .. "/values", dtype)
end

function Losses.listwise_softmax(graph, labels, scores, options)
  options = options or {}
  local name = options.name or "listwise_softmax"
  local dtype = options.dtype or "float32"
  local values = listwise_values(graph, labels, scores, name, dtype)
  values = tf.mul(graph, values, tf.constant(graph, -1, name .. "/minus_one",
    dtype), name .. "/negative_values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.ListwiseSoftmax = Losses.listwise_softmax

function Losses.soft_ndcg(graph, labels, scores, options)
  options = options or {}
  local name = options.name or "soft_ndcg"
  local dtype = options.dtype or "float32"
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  scores = tf.cast(graph, scores, scores.dtype or dtype, dtype,
    name .. "/scores")
  local probabilities = tf.nn.softmax(graph, scores, name .. "/probabilities",
    dtype)
  local gains = tf.sub(graph, tf.pow(graph, tf.constant(graph, 2,
    name .. "/two", dtype), labels, name .. "/gains", dtype),
    tf.constant(graph, 1, name .. "/one", dtype), name .. "/discounted_gains",
    dtype)
  local dcg = tf.reduce_sum(graph, tf.mul(graph, probabilities, gains,
    name .. "/dcg_product", dtype), { 1 }, name .. "/dcg", dtype, false)
  local ideal = tf.reduce_sum(graph, gains, { 1 }, name .. "/ideal", dtype,
    false)
  ideal = tf.maximum(graph, ideal, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_ideal", dtype)
  local ratio = tf.div(graph, dcg, ideal, name .. "/ratio", dtype)
  local values = tf.sub(graph, tf.constant(graph, 1, name .. "/one_result",
    dtype), ratio, name .. "/values", dtype)
  return reduce_elementwise(graph, values, options, name, dtype,
    "sum_over_batch_size")
end

Losses.SoftNDCG = Losses.soft_ndcg

local function normalized_rows(graph, input, name, dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local total = tf.reduce_sum(graph, squared, { 1 }, name .. "/total", dtype,
    true)
  local norm = tf.sqrt(graph, tf.maximum(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_total", dtype), name .. "/norm",
    dtype)
  return tf.div(graph, input, norm, name .. "/normalized", dtype)
end

local function auxiliary_identity_matrix(graph, size, name, dtype)
  local values = {}
  for row = 1, size do
    values[row] = {}
    for column = 1, size do values[row][column] = row == column and 1 or 0 end
  end
  return tf.constant(graph, values, name, dtype)
end

function Losses.nt_xent(graph, first, second, options)
  options = options or {}
  local name = options.name or "nt_xent"
  local dtype = options.dtype or "float32"
  local temperature = options.temperature or 0.1
  if type(temperature) ~= "number" or temperature <= 0 then
    error(name .. " temperature must be positive", 3)
  end
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  first = tf.reshape(graph, tf.cast(graph, first, first.dtype or dtype, dtype,
    name .. "/first"), shape, name .. "/first_reshaped", dtype)
  second = tf.reshape(graph, tf.cast(graph, second, second.dtype or dtype,
    dtype, name .. "/second"), shape, name .. "/second_reshaped", dtype)
  local normalized_first = normalized_rows(graph, first,
    name .. "/first_norm", dtype)
  local normalized_second = normalized_rows(graph, second,
    name .. "/second_norm", dtype)
  local similarities = tf.matmul(graph, normalized_first, normalized_second,
    name .. "/similarities", dtype, { transpose_b = true })
  similarities = tf.div(graph, similarities, tf.constant(graph, temperature,
    name .. "/temperature", dtype), name .. "/scaled", dtype)
  local log_probabilities = tf.nn.log_softmax(graph, similarities,
    name .. "/log_probabilities", dtype)
  local size = options.input_shape and options.input_shape[1] or 0
  if size < 1 then
    error(name .. " requires options.input_shape", 3)
  end
  local indices = {}
  for index = 1, size do indices[index] = { index - 1, index - 1 } end
  local diagonal = tf.gather_nd(graph, log_probabilities,
    tf.constant(graph, indices, name .. "/indices", "int32"),
    name .. "/diagonal", dtype, "int32")
  local values = tf.mul(graph, diagonal, tf.constant(graph, -1,
    name .. "/minus_one", dtype), name .. "/values", dtype)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Losses.NTXent = Losses.nt_xent

function Losses.barlow_twins(graph, first, second, options)
  options = options or {}
  local name = options.name or "barlow_twins"
  local dtype = options.dtype or "float32"
  first = tf.cast(graph, first, first.dtype or dtype, dtype, name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local size = shape[1]
  first = tf.reshape(graph, first, shape, name .. "/first_reshaped", dtype)
  second = tf.reshape(graph, second, shape, name .. "/second_reshaped", dtype)
  local normalized_first = normalized_rows(graph, first,
    name .. "/first_norm", dtype)
  local normalized_second = normalized_rows(graph, second,
    name .. "/second_norm", dtype)
  local transposed = tf.transpose(graph, normalized_first, { 1, 0 },
    name .. "/first_transposed", dtype)
  local correlation = tf.matmul(graph, transposed, normalized_second,
    name .. "/correlation_raw", dtype)
  correlation = tf.div(graph, correlation, tf.constant(graph, size,
    name .. "/batch", dtype), name .. "/correlation", dtype)
  local identity = auxiliary_identity_matrix(graph, size, name .. "/identity", dtype)
  local diagonal = tf.mul(graph, correlation, identity, name .. "/diagonal",
    dtype)
  local off_diagonal = tf.sub(graph, correlation, diagonal,
    name .. "/off_diagonal", dtype)
  local diagonal_loss = tf.reduce_sum(graph, tf.square(graph, tf.sub(graph,
    diagonal, identity, name .. "/diagonal_difference", dtype),
    name .. "/diagonal_squared", dtype), { 0, 1 }, name .. "/diagonal_loss",
    dtype, false)
  local off_diagonal_loss = tf.reduce_sum(graph, tf.square(graph, off_diagonal,
    name .. "/off_diagonal_squared", dtype), { 0, 1 },
    name .. "/off_diagonal_loss", dtype, false)
  return tf.add(graph, diagonal_loss, off_diagonal_loss, name, dtype)
end

Losses.BarlowTwins = Losses.barlow_twins

function Losses.vicreg_invariance(graph, first, second, options)
  options = options or {}
  local name = options.name or "vicreg_invariance"
  local dtype = options.dtype or "float32"
  first = tf.cast(graph, first, first.dtype or dtype, dtype, name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  local difference = tf.sub(graph, first, second, name .. "/difference", dtype)
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", dtype), { 0, 1 }, name, dtype, false)
end

Losses.VICRegInvariance = Losses.vicreg_invariance

function Losses.vicreg_variance(graph, first, second, options)
  options = options or {}
  local name = options.name or "vicreg_variance"
  local dtype = options.dtype or "float32"
  first = tf.cast(graph, first, first.dtype or dtype, dtype, name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  local function variance_penalty(input, label)
    local mean = tf.reduce_mean(graph, input, { 0 }, name .. "/" .. label ..
      "_mean", dtype, true)
    local centered = tf.sub(graph, input, mean, name .. "/" .. label ..
      "_centered", dtype)
    local variance = tf.reduce_mean(graph, tf.square(graph, centered,
      name .. "/" .. label .. "_squared", dtype), { 0 },
      name .. "/" .. label .. "_variance", dtype, false)
    local deviation = tf.sqrt(graph, tf.add(graph, variance,
      tf.constant(graph, 1e-4, name .. "/" .. label .. "_epsilon", dtype),
      name .. "/" .. label .. "_regularized", dtype), name .. "/" .. label ..
      "_deviation", dtype)
    return tf.reduce_mean(graph, tf.maximum(graph, tf.sub(graph,
      tf.constant(graph, 1, name .. "/" .. label .. "_one", dtype), deviation,
      name .. "/" .. label .. "_difference", dtype), tf.constant(graph, 0,
      name .. "/" .. label .. "_zero", dtype), name .. "/" .. label ..
      "_penalty", dtype), { 0 }, name .. "/" .. label .. "_mean_penalty",
      dtype, false)
  end
  return tf.add(graph, variance_penalty(first, "first"),
    variance_penalty(second, "second"), name, dtype)
end

Losses.VICRegVariance = Losses.vicreg_variance

function Losses.vicreg_covariance(graph, first, second, options)
  options = options or {}
  local name = options.name or "vicreg_covariance"
  local dtype = options.dtype or "float32"
  first = tf.cast(graph, first, first.dtype or dtype, dtype, name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 2 or shape[1] < 2 then
    error(name .. " requires a rank-2 input_shape with batch >= 2", 3)
  end
  local size = shape[1]
  first = tf.reshape(graph, first, shape, name .. "/first_reshaped", dtype)
  second = tf.reshape(graph, second, shape, name .. "/second_reshaped", dtype)
  local function covariance_penalty(input, label)
    local mean = tf.reduce_mean(graph, input, { 0 }, name .. "/" .. label ..
      "_mean", dtype, true)
    local centered = tf.sub(graph, input, mean, name .. "/" .. label ..
      "_centered", dtype)
    local transposed = tf.transpose(graph, centered, { 1, 0 },
      name .. "/" .. label .. "_transposed", dtype)
    local covariance = tf.matmul(graph, transposed, centered,
      name .. "/" .. label .. "_raw", dtype)
    covariance = tf.div(graph, covariance, tf.constant(graph, size - 1,
      name .. "/" .. label .. "_samples", dtype), name .. "/" .. label ..
      "_covariance", dtype)
    local identity = auxiliary_identity_matrix(graph, size, name .. "/" .. label ..
      "_identity", dtype)
    local off_diagonal = tf.sub(graph, covariance, tf.mul(graph, covariance,
      identity, name .. "/" .. label .. "_diagonal", dtype),
      name .. "/" .. label .. "_off_diagonal", dtype)
    return tf.reduce_sum(graph, tf.square(graph, off_diagonal,
      name .. "/" .. label .. "_squared_off", dtype), { 0, 1 },
      name .. "/" .. label .. "_penalty", dtype, false)
  end
  return tf.add(graph, covariance_penalty(first, "first"),
    covariance_penalty(second, "second"), name, dtype)
end

Losses.VICRegCovariance = Losses.vicreg_covariance

local function ordinal_values(graph, labels, predictions, options, name)
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local classes = shape[2] + 1
  local logits = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/logits")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local threshold_targets = {}
  for threshold = 1, classes - 1 do
    threshold_targets[threshold] = tf.cast(graph, tf.greater_equal(graph,
      targets, tf.constant(graph, threshold, name .. "/threshold_" .. threshold,
        "int32"), name .. "/condition_" .. threshold, "int32"), "bool",
      "float32", name .. "/target_" .. threshold)
  end
  return logits, targets, tf.stack(graph, threshold_targets, 1,
    name .. "/threshold_targets", "float32"), classes
end

local function logistic_loss(graph, logits, targets, name)
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local absolute = tf.abs(graph, logits, name .. "/absolute", "float32")
  local exponential = tf.exp(graph, tf.mul(graph, absolute,
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/negative_absolute", "float32"), name .. "/exponential",
    "float32")
  local stable = tf.add(graph, tf.maximum(graph, logits, zero,
    name .. "/positive", "float32"), tf.log(graph, tf.add(graph,
    tf.constant(graph, 1, name .. "/one", "float32"), exponential,
    name .. "/log_argument", "float32"), name .. "/log", "float32"),
    name .. "/stable", "float32")
  return tf.sub(graph, stable, tf.mul(graph, logits, targets,
    name .. "/weighted", "float32"), name .. "/loss", "float32")
end

function Losses.ordinal_binary(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "ordinal_binary"
  local logits, _, targets = ordinal_values(graph, labels, predictions,
    options, name)
  local values = logistic_loss(graph, logits, targets, name)
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.OrdinalBinary = Losses.ordinal_binary

function Losses.ordinal_mse(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "ordinal_mse"
  local logits, _, targets = ordinal_values(graph, labels, predictions,
    options, name)
  local probabilities = tf.nn.sigmoid(graph, logits, name .. "/probabilities",
    "float32")
  local values = tf.square(graph, tf.sub(graph, probabilities, targets,
    name .. "/difference", "float32"), name .. "/squared", "float32")
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.OrdinalMSE = Losses.ordinal_mse

function Losses.coral(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "coral"
  local weight = options.consistency_weight or 0.1
  local logits, _, targets = ordinal_values(graph, labels, predictions,
    options, name)
  local values = logistic_loss(graph, logits, targets, name)
  local base = tf.reduce_mean(graph, values, { 1 }, name .. "/base", "float32",
    false)
  local thresholds = options.input_shape[2]
  if thresholds > 1 then
    local previous = tf.slice(graph, logits, { 0, 0 },
      { -1, thresholds - 1 }, name .. "/previous", "float32")
    local next_values = tf.slice(graph, logits, { 0, 1 },
      { -1, thresholds - 1 }, name .. "/next", "float32")
    local violations = tf.maximum(graph, tf.sub(graph, next_values,
      previous, name .. "/violations", "float32"), tf.constant(graph, 0,
      name .. "/penalty_zero", "float32"), name .. "/penalty_positive",
      "float32")
    base = tf.add(graph, base, tf.mul(graph, tf.reduce_mean(graph, violations,
      { 1 }, name .. "/violation_mean", "float32", false),
      tf.constant(graph, weight, name .. "/weight", "float32"),
      name .. "/weighted_violations", "float32"), name .. "/with_penalty",
      "float32")
  end
  return reduce_elementwise(graph, base, options, name, "float32",
    "sum_over_batch_size")
end

Losses.CORAL = Losses.coral

function Losses.earth_mover(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "earth_mover"
  local logits, _, targets = ordinal_values(graph, labels, predictions,
    options, name)
  local probabilities = tf.nn.sigmoid(graph, logits, name .. "/probabilities",
    "float32")
  local values = tf.abs(graph, tf.sub(graph, probabilities, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  local per_sample = tf.reduce_sum(graph, values, { 1 }, name .. "/sum",
    "float32", false)
  return tf.reduce_mean(graph, per_sample, { 0 }, name, "float32", false)
end

Losses.EarthMover = Losses.earth_mover

function Losses.ordinal_ce(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "ordinal_ce"
  local logits, targets, _, classes = ordinal_values(graph, labels, predictions,
    options, name)
  local probabilities = tf.nn.sigmoid(graph, logits, name .. "/probabilities",
    "float32")
  local columns = {}
  columns[1] = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.slice(graph, probabilities, { 0, 0 }, { -1, 1 }, name .. "/first_slice",
      "float32"), name .. "/class_1", "float32")
  for index = 2, classes - 1 do
    columns[index] = tf.sub(graph, tf.slice(graph, probabilities,
      { 0, index - 2 }, { -1, 1 }, name .. "/middle_a_" .. index, "float32"),
      tf.slice(graph, probabilities, { 0, index - 1 }, { -1, 1 },
        name .. "/middle_b_" .. index, "float32"), name .. "/class_" .. index,
      "float32")
  end
  columns[classes] = tf.slice(graph, probabilities, { 0, classes - 2 },
    { -1, 1 }, name .. "/last_slice", "float32")
  local class_probabilities = tf.stack(graph, columns, 1,
    name .. "/class_probabilities_raw", "float32")
  local batch = options.input_shape[1]
  class_probabilities = tf.reshape(graph, class_probabilities,
    { batch, classes }, name .. "/class_probabilities", "float32")
  class_probabilities = tf.clip_by_value(graph, class_probabilities, 1e-7,
    1, name .. "/clipped", "float32")
  local one_hot = tf.one_hot(graph, targets, classes, { name = name .. "/one_hot",
    dtype = "float32" })
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, one_hot,
    tf.log(graph, class_probabilities, name .. "/log", "float32"),
    name .. "/products", "float32"), { 1 }, name .. "/sum", "float32", false),
    tf.constant(graph, -1, name .. "/minus_one", "float32"), name .. "/values",
    "float32")
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.OrdinalCE = Losses.ordinal_ce

local function margin_components(graph, labels, embeddings, weights, options,
    name)
  local shape = options.input_shape or embeddings.shape
  local classes = options.num_classes
  if type(shape) ~= "table" or #shape ~= 2 or type(classes) ~= "number" then
    error(name .. " requires rank-2 embeddings and num_classes", 3)
  end
  local features = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local matrix = tf.cast(graph, weights, weights.dtype or "float32", "float32",
    name .. "/weights")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local normalized_features = normalized_rows(graph, features,
    name .. "/feature_norm", "float32")
  local normalized_weights = normalized_rows(graph, matrix,
    name .. "/weight_norm", "float32")
  local transposed = tf.transpose(graph, normalized_weights, { 1, 0 },
    name .. "/weights_transposed", "float32")
  local cosines = tf.matmul(graph, normalized_features, transposed,
    name .. "/cosine", "float32")
  local one_hot = tf.one_hot(graph, targets, classes,
    { name = name .. "/one_hot", dtype = "float32" })
  return cosines, one_hot, targets
end

local function margin_ce(graph, logits, one_hot, name)
  local log_probabilities = tf.nn.log_softmax(graph, logits,
    name .. "/log_probabilities", "float32")
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, one_hot,
    log_probabilities, name .. "/products", "float32"), { 1 },
    name .. "/sum", "float32", false), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

local function angular_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function angular_cos(graph, input, name)
  local desc = graph:new_operation("Cos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

function Losses.cosface(graph, labels, embeddings, weights, options)
  options = options or {}
  local name = options.name or "cosface"
  local scale = options.scale or 30
  local margin = options.margin or 0.35
  local cosines, one_hot = margin_components(graph, labels, embeddings, weights,
    options, name)
  local adjusted = tf.sub(graph, cosines, tf.mul(graph, one_hot, tf.constant(
    graph, margin, name .. "/margin", "float32"), name .. "/margin_values",
    "float32"), name .. "/adjusted", "float32")
  local logits = tf.mul(graph, adjusted, tf.constant(graph, scale,
    name .. "/scale", "float32"), name .. "/logits", "float32")
  return margin_ce(graph, logits, one_hot, name)
end

Losses.CosFace = Losses.cosface

function Losses.angular_softmax(graph, labels, embeddings, weights, options)
  options = options or {}
  local name = options.name or "angular_softmax"
  local scale = options.scale or 30
  local cosines, one_hot = margin_components(graph, labels, embeddings, weights,
    options, name)
  local logits = tf.mul(graph, cosines, tf.constant(graph, scale,
    name .. "/scale", "float32"), name .. "/logits", "float32")
  return margin_ce(graph, logits, one_hot, name)
end

Losses.AngularSoftmax = Losses.angular_softmax

function Losses.arcface(graph, labels, embeddings, weights, options)
  options = options or {}
  local name = options.name or "arcface"
  local scale = options.scale or 30
  local margin = options.margin or 0.5
  local cosines, one_hot = margin_components(graph, labels, embeddings, weights,
    options, name)
  local angle = angular_acos(graph, cosines, name .. "/angle")
  local adjusted_angle = tf.add(graph, angle, tf.mul(graph, one_hot,
    tf.constant(graph, margin, name .. "/margin", "float32"),
    name .. "/margin_values", "float32"), name .. "/adjusted_angle", "float32")
  local adjusted = angular_cos(graph, adjusted_angle, name .. "/adjusted")
  local logits = tf.add(graph, tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), one_hot, name .. "/negative_mask", "float32"),
    cosines, name .. "/other_logits", "float32"), tf.mul(graph, one_hot,
    adjusted, name .. "/target_logits", "float32"), name .. "/combined",
    "float32")
  logits = tf.mul(graph, logits, tf.constant(graph, scale, name .. "/scale",
    "float32"), name .. "/logits", "float32")
  return margin_ce(graph, logits, one_hot, name)
end

Losses.ArcFace = Losses.arcface

function Losses.sphereface(graph, labels, embeddings, weights, options)
  options = options or {}
  local name = options.name or "sphereface"
  local scale = options.scale or 30
  local margin = options.margin or 1
  local cosines, one_hot = margin_components(graph, labels, embeddings, weights,
    options, name)
  local angle = angular_acos(graph, cosines, name .. "/angle")
  local adjusted = angular_cos(graph, tf.mul(graph, angle, tf.constant(graph,
    margin, name .. "/margin", "float32"), name .. "/scaled_angle",
    "float32"), name .. "/adjusted")
  local logits = tf.add(graph, tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), one_hot, name .. "/negative_mask", "float32"),
    cosines, name .. "/other_logits", "float32"), tf.mul(graph, one_hot,
    adjusted, name .. "/target_logits", "float32"), name .. "/combined",
    "float32")
  logits = tf.mul(graph, logits, tf.constant(graph, scale, name .. "/scale",
    "float32"), name .. "/logits", "float32")
  return margin_ce(graph, logits, one_hot, name)
end

Losses.SphereFace = Losses.sphereface

function Losses.center(graph, labels, embeddings, options)
  options = options or {}
  local name = options.name or "center"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or embeddings.shape
  local classes = options.num_classes
  if type(shape) ~= "table" or #shape ~= 2 or type(classes) ~= "number" then
    error(name .. " requires rank-2 embeddings and num_classes", 3)
  end
  local features = tf.cast(graph, embeddings, embeddings.dtype or dtype, dtype,
    name .. "/embeddings")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local centers
  if options.centers ~= nil then
    centers = tf.cast(graph, options.centers, options.centers.dtype or dtype,
      dtype, name .. "/centers")
  else
    centers = tf.variable(graph, tf.zeros(graph, { classes, shape[2] },
      name .. "/initial_centers", dtype), name .. "/centers_var",
      { dtype = dtype }).read
  end
  local assigned = tf.gather(graph, centers, targets, 0, name .. "/assigned",
    dtype, "int32")
  local difference = tf.sub(graph, features, assigned, name .. "/difference",
    dtype)
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", dtype), { 0, 1 }, name, dtype, false)
end

Losses.Center = Losses.center

local function binary_logits_values(graph, labels, logits, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  logits = tf.cast(graph, logits, logits.dtype or "float32", "float32",
    name .. "/logits")
  return labels, logits
end

local function stable_bce(graph, logits, labels, name)
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local absolute = tf.abs(graph, logits, name .. "/absolute", "float32")
  local exponential = tf.exp(graph, tf.mul(graph, absolute,
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/negative_absolute", "float32"), name .. "/exponential",
    "float32")
  local stable = tf.add(graph, tf.maximum(graph, logits, zero,
    name .. "/positive", "float32"), tf.log(graph, tf.add(graph,
    tf.constant(graph, 1, name .. "/one", "float32"), exponential,
    name .. "/log_argument", "float32"), name .. "/log", "float32"),
    name .. "/stable", "float32")
  return tf.sub(graph, stable, tf.mul(graph, logits, labels,
    name .. "/weighted", "float32"), name .. "/loss", "float32")
end

function Losses.bce_with_logits(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "bce_with_logits"
  local targets, values = binary_logits_values(graph, labels, logits, name)
  local losses = stable_bce(graph, values, targets, name)
  return reduce_elementwise(graph, losses, options, name, "float32",
    "sum_over_batch_size")
end

Losses.BCEWithLogits = Losses.bce_with_logits

function Losses.class_balanced_bce(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "class_balanced_bce"
  local targets, values = binary_logits_values(graph, labels, logits, name)
  local weights = options.positive_weights
  if type(weights) == "table" then
    weights = tf.constant(graph, weights, name .. "/weights", "float32")
  elseif type(weights) == "number" then
    weights = tf.constant(graph, weights, name .. "/weight", "float32")
  else
    weights = tf.constant(graph, 1, name .. "/default_weight", "float32")
  end
  local weight_scale = tf.add(graph, tf.constant(graph, 1,
    name .. "/one_scale", "float32"), tf.mul(graph, targets, tf.sub(graph,
    weights, tf.constant(graph, 1, name .. "/one_weight", "float32"),
    name .. "/weight_difference", "float32"), name .. "/positive_scale",
    "float32"), name .. "/scale", "float32")
  local losses = tf.mul(graph, stable_bce(graph, values, targets, name),
    weight_scale, name .. "/weighted_losses", "float32")
  return reduce_elementwise(graph, losses, options, name, "float32",
    "sum_over_batch_size")
end

Losses.ClassBalancedBCE = Losses.class_balanced_bce

function Losses.asymmetric_focal(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "asymmetric_focal"
  local gamma_positive = options.gamma_positive or 0
  local gamma_negative = options.gamma_negative or 4
  local clip = options.clip or 0.05
  local targets, values = binary_logits_values(graph, labels, logits, name)
  local probabilities = tf.nn.sigmoid(graph, values, name .. "/probabilities",
    "float32")
  local positive = tf.maximum(graph, tf.sub(graph, probabilities,
    tf.constant(graph, clip, name .. "/clip", "float32"),
    name .. "/positive_probability", "float32"), tf.constant(graph, 0,
    name .. "/zero_positive", "float32"), name .. "/positive_clipped",
    "float32")
  local negative = tf.maximum(graph, tf.sub(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one", "float32"), probabilities,
    name .. "/negative_probability", "float32"), tf.constant(graph, clip,
    name .. "/clip_negative", "float32"), name .. "/negative_probability_clipped",
    "float32"), tf.constant(graph, 0, name .. "/zero_negative", "float32"),
    name .. "/negative_clipped", "float32")
  local positive_log = tf.log(graph, tf.maximum(graph, positive,
    tf.constant(graph, 1e-7, name .. "/positive_epsilon", "float32"),
    name .. "/safe_positive", "float32"), name .. "/positive_log", "float32")
  local negative_log = tf.log(graph, tf.maximum(graph, negative,
    tf.constant(graph, 1e-7, name .. "/negative_epsilon", "float32"),
    name .. "/safe_negative", "float32"), name .. "/negative_log", "float32")
  local positive_loss = tf.mul(graph, tf.mul(graph, targets, tf.pow(graph,
    tf.sub(graph, tf.constant(graph, 1, name .. "/one_power", "float32"),
      positive, name .. "/positive_base", "float32"), tf.constant(graph,
      gamma_positive, name .. "/gamma_positive", "float32"),
    name .. "/positive_power", "float32"), name .. "/positive_weighted",
    "float32"), positive_log, name .. "/positive_log_weighted", "float32")
  local negative_loss = tf.mul(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_negative", "float32"), targets,
    name .. "/negative_targets", "float32"), tf.pow(graph, negative,
    tf.constant(graph, gamma_negative, name .. "/gamma_negative", "float32"),
    name .. "/negative_power", "float32"), name .. "/negative_weighted",
    "float32"), negative_log, name .. "/negative_log_weighted", "float32")
  local values_out = tf.mul(graph, tf.add(graph, positive_loss, negative_loss,
    name .. "/combined", "float32"), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/values", "float32")
  return reduce_elementwise(graph, values_out, options, name, "float32",
    "sum_over_batch_size")
end

Losses.AsymmetricFocal = Losses.asymmetric_focal

function Losses.multilabel_soft_margin(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "multilabel_soft_margin"
  local targets, values = binary_logits_values(graph, labels, logits, name)
  local signed = tf.sub(graph, tf.mul(graph, targets, tf.constant(graph, 2,
    name .. "/two", "float32"), name .. "/signed_targets", "float32"),
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/signed", "float32")
  local margins = tf.maximum(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/margin", "float32"), tf.mul(graph, signed, values,
    name .. "/product", "float32"), name .. "/margin_difference", "float32"),
    tf.constant(graph, 0, name .. "/zero", "float32"), name .. "/margins",
    "float32")
  local per_sample = tf.reduce_sum(graph, margins, { 1 },
    name .. "/per_sample", "float32", false)
  return reduce_elementwise(graph, per_sample, options, name, "float32",
    "sum_over_batch_size")
end

Losses.MultilabelSoftMargin = Losses.multilabel_soft_margin

function Losses.focal_bce(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "focal_bce"
  local gamma = options.gamma or 2
  local alpha = options.alpha or 0.25
  local targets, values = binary_logits_values(graph, labels, logits, name)
  local probabilities = tf.nn.sigmoid(graph, values, name .. "/probabilities",
    "float32")
  local p_t = tf.add(graph, tf.mul(graph, targets, probabilities,
    name .. "/positive_probability", "float32"), tf.mul(graph, tf.sub(graph,
      tf.constant(graph, 1, name .. "/one", "float32"), targets,
      name .. "/negative_targets", "float32"), tf.sub(graph,
        tf.constant(graph, 1, name .. "/one_probability", "float32"),
        probabilities, name .. "/negative_probability", "float32"),
    name .. "/negative_weighted", "float32"), name .. "/p_t", "float32")
  local alpha_t = tf.add(graph, tf.mul(graph, targets, tf.constant(graph, alpha,
    name .. "/alpha", "float32"), name .. "/alpha_positive", "float32"),
    tf.mul(graph, tf.sub(graph, tf.constant(graph, 1, name .. "/one_alpha",
      "float32"), targets, name .. "/negative_targets_alpha", "float32"),
      tf.constant(graph, 1 - alpha, name .. "/one_minus_alpha", "float32"),
      name .. "/alpha_negative", "float32"), name .. "/alpha_t", "float32")
  local modulating = tf.pow(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_modulating", "float32"), p_t, name .. "/modulating_base",
    "float32"), tf.constant(graph, gamma, name .. "/gamma", "float32"),
    name .. "/modulating", "float32")
  local losses = tf.mul(graph, tf.mul(graph, tf.mul(graph, tf.constant(graph,
    -1, name .. "/minus_one", "float32"), alpha_t, name .. "/negative_alpha",
    "float32"), modulating, name .. "/weighted_modulating", "float32"),
    tf.log(graph, tf.maximum(graph, p_t, tf.constant(graph, 1e-7,
      name .. "/epsilon", "float32"), name .. "/safe_p_t", "float32"),
      name .. "/log_p_t", "float32"), name .. "/losses", "float32")
  return reduce_elementwise(graph, losses, options, name, "float32",
    "sum_over_batch_size")
end

Losses.FocalBCE = Losses.focal_bce

local function class_weight_tensor(graph, weights, name)
  if type(weights) ~= "table" or #weights == 0 then
    error(name .. " requires a non-empty weights table", 3)
  end
  return tf.constant(graph, weights, name .. "/weights", "float32")
end

local function class_targets(graph, labels, predictions, options, name)
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local logits = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/logits")
  return targets, logits, shape[2]
end

local function sparse_ce_values(graph, targets, logits, classes, name)
  local log_probabilities = tf.nn.log_softmax(graph, logits,
    name .. "/log_probabilities", "float32")
  local one_hot = tf.one_hot(graph, targets, classes,
    { name = name .. "/one_hot", dtype = "float32" })
  local selected = tf.reduce_sum(graph, tf.mul(graph, one_hot,
    log_probabilities, name .. "/products", "float32"), { 1 },
    name .. "/selected", "float32", false)
  return tf.mul(graph, selected, tf.constant(graph, -1, name .. "/minus_one",
    "float32"), name .. "/values", "float32"), one_hot, log_probabilities
end

function Losses.balanced_softmax(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "balanced_softmax"
  local tau = options.tau or 1
  local targets, values, classes = class_targets(graph, labels, logits, options,
    name)
  local priors = options.priors
  if type(priors) ~= "table" or #priors ~= classes then
    error(name .. " priors must match num_classes", 3)
  end
  local log_priors = tf.log(graph, tf.constant(graph, priors,
    name .. "/priors", "float32"), name .. "/log_priors", "float32")
  local adjusted = tf.add(graph, values, tf.mul(graph, log_priors,
    tf.constant(graph, tau, name .. "/tau", "float32"), name .. "/scaled",
    "float32"), name .. "/adjusted", "float32")
  local losses = sparse_ce_values(graph, targets, adjusted, classes, name)
  return reduce_elementwise(graph, losses, options, name, "float32",
    "sum_over_batch_size")
end

Losses.BalancedSoftmax = Losses.balanced_softmax

function Losses.class_balanced_focal(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "class_balanced_focal"
  local gamma = options.gamma or 2
  local targets, values, classes = class_targets(graph, labels, logits, options,
    name)
  local weights = class_weight_tensor(graph, options.weights, name)
  if #options.weights ~= classes then
    error(name .. " weights must match num_classes", 3)
  end
  local losses, one_hot, log_probabilities = sparse_ce_values(graph, targets,
    values, classes, name)
  local probabilities = tf.exp(graph, tf.mul(graph, one_hot, log_probabilities,
    name .. "/target_log", "float32"), name .. "/target_probabilities",
    "float32")
  local summed = tf.reshape(graph, tf.reduce_sum(graph, probabilities, { 1 },
    name .. "/target_sum", "float32", false), { -1 }, name .. "/target_flat",
    "float32")
  local modulating = tf.pow(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), summed, name .. "/modulating_base", "float32"),
    tf.constant(graph, gamma, name .. "/gamma", "float32"),
    name .. "/modulating", "float32")
  local selected_weights = tf.gather(graph, weights, targets, 0,
    name .. "/selected_weights", "float32", "int32")
  local weighted = tf.mul(graph, tf.mul(graph, losses, modulating,
    name .. "/modulated", "float32"), selected_weights,
    name .. "/weighted_losses", "float32")
  return reduce_elementwise(graph, weighted, options, name, "float32",
    "sum_over_batch_size")
end

Losses.ClassBalancedFocal = Losses.class_balanced_focal

function Losses.weighted_binary_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "weighted_binary_crossentropy"
  local positive_weight = options.positive_weight or 1
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.clip_by_value(graph, predictions, 1e-7, 1 - 1e-7,
    name .. "/clipped", "float32")
  local positive = tf.mul(graph, tf.mul(graph, labels, tf.constant(graph,
    positive_weight, name .. "/positive_weight", "float32"),
    name .. "/positive_weighted", "float32"), tf.log(graph, predictions,
    name .. "/positive_log", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), labels, name .. "/negative_labels", "float32"),
    tf.log(graph, tf.sub(graph, tf.constant(graph, 1, name .. "/one_log",
      "float32"), predictions, name .. "/negative_probability", "float32"),
    name .. "/negative_log", "float32"), name .. "/negative", "float32")
  local values = tf.mul(graph, tf.add(graph, positive, negative,
    name .. "/combined", "float32"), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/values", "float32")
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.WeightedBinaryCrossentropy = Losses.weighted_binary_crossentropy

function Losses.weighted_categorical_crossentropy(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "weighted_categorical_crossentropy"
  local weights = class_weight_tensor(graph, options.weights, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.clip_by_value(graph, predictions, 1e-7, 1,
    name .. "/clipped", "float32")
  local weighted = tf.mul(graph, labels, weights, name .. "/weighted_labels",
    "float32")
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, weighted,
    tf.log(graph, predictions, name .. "/log", "float32"),
    name .. "/products", "float32"), { 1 }, name .. "/sum", "float32", false),
    tf.constant(graph, -1, name .. "/minus_one", "float32"), name .. "/values",
    "float32")
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.WeightedCategoricalCrossentropy =
  Losses.weighted_categorical_crossentropy

function Losses.weighted_sparse_categorical_crossentropy(graph, labels,
    predictions, options)
  options = options or {}
  local name = options.name or "weighted_sparse_categorical_crossentropy"
  local targets, values, classes = class_targets(graph, labels, predictions,
    options, name)
  local weights = class_weight_tensor(graph, options.weights, name)
  if #options.weights ~= classes then
    error(name .. " weights must match num_classes", 3)
  end
  local losses = sparse_ce_values(graph, targets, values, classes, name)
  local selected_weights = tf.gather(graph, weights, targets, 0,
    name .. "/selected_weights", "float32", "int32")
  local weighted = tf.mul(graph, losses, selected_weights,
    name .. "/weighted_losses", "float32")
  return reduce_elementwise(graph, weighted, options, name, "float32",
    "sum_over_batch_size")
end

Losses.WeightedSparseCategoricalCrossentropy =
  Losses.weighted_sparse_categorical_crossentropy

local function probability_ce(graph, labels, predictions, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.clip_by_value(graph, predictions, 1e-7, 1,
    name .. "/clipped", "float32")
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, labels,
    tf.log(graph, predictions, name .. "/log", "float32"),
    name .. "/products", "float32"), { 1 }, name .. "/sum", "float32", false),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/values", "float32")
  return values, labels, predictions
end

function Losses.symmetric_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "symmetric_crossentropy"
  local beta = options.beta or 1
  local values, target, output = probability_ce(graph, labels, predictions,
    name)
  target = tf.clip_by_value(graph, target, 1e-7, 1, name .. "/target_clipped",
    "float32")
  local reverse = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, output,
    tf.log(graph, target, name .. "/reverse_log", "float32"),
    name .. "/reverse_products", "float32"), { 1 },
    name .. "/reverse_sum", "float32", false), tf.constant(graph, -1,
    name .. "/reverse_minus_one", "float32"), name .. "/reverse", "float32")
  local combined = tf.add(graph, values, tf.mul(graph, tf.constant(graph, beta,
    name .. "/beta", "float32"), reverse, name .. "/reverse_weighted",
    "float32"), name .. "/combined", "float32")
  return reduce_elementwise(graph, combined, options, name, "float32",
    "sum_over_batch_size")
end

Losses.SymmetricCrossentropy = Losses.symmetric_crossentropy

function Losses.generalized_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "generalized_crossentropy"
  local q = options.q or 0.7
  local values = probability_ce(graph, labels, predictions, name)
  local exponential = tf.exp(graph, tf.mul(graph, values,
    tf.constant(graph, -1, name .. "/negative_one", "float32"),
    name .. "/negative", "float32"), name .. "/exponential", "float32")
  local powered = tf.pow(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), exponential, name .. "/base", "float32"),
    tf.constant(graph, q, name .. "/q", "float32"), name .. "/powered",
    "float32")
  local loss_values = tf.div(graph, powered, tf.constant(graph, q,
    name .. "/q_divisor", "float32"), name .. "/losses", "float32")
  return reduce_elementwise(graph, loss_values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.GeneralizedCrossentropy = Losses.generalized_crossentropy

function Losses.taylor_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "taylor_crossentropy"
  local values = probability_ce(graph, labels, predictions, name)
  local squared = tf.square(graph, values, name .. "/squared", "float32")
  local cubed = tf.mul(graph, squared, values, name .. "/cubed", "float32")
  local loss_values = tf.add(graph, tf.sub(graph, values, tf.div(graph, squared,
    tf.constant(graph, 2, name .. "/two", "float32"), name .. "/quadratic",
    "float32"), name .. "/linear", "float32"), tf.div(graph, cubed,
    tf.constant(graph, 3, name .. "/three", "float32"), name .. "/cubic",
    "float32"), name .. "/losses", "float32")
  return reduce_elementwise(graph, loss_values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.TaylorCrossentropy = Losses.taylor_crossentropy

function Losses.normalized_crossentropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "normalized_crossentropy"
  local values = probability_ce(graph, labels, predictions, name)
  local denominator = tf.add(graph, values, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/denominator", "float32")
  local loss_values = tf.div(graph, values, denominator, name .. "/losses",
    "float32")
  return reduce_elementwise(graph, loss_values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.NormalizedCrossentropy = Losses.normalized_crossentropy

function Losses.bi_tempered(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "bi_tempered"
  local t1 = options.t1 or 1
  if type(t1) ~= "number" or t1 <= 0 then
    error(name .. " t1 must be positive", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  logits = tf.cast(graph, logits, logits.dtype or "float32", "float32",
    name .. "/logits")
  local scaled = tf.div(graph, logits, tf.constant(graph, t1,
    name .. "/t1", "float32"), name .. "/scaled", "float32")
  local log_probabilities = tf.nn.log_softmax(graph, scaled,
    name .. "/log_probabilities", "float32")
  local values = tf.mul(graph, tf.reduce_sum(graph, tf.mul(graph, labels,
    log_probabilities, name .. "/products", "float32"), { 1 },
    name .. "/sum", "float32", false), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/values", "float32")
  return reduce_elementwise(graph, values, options, name, "float32",
    "sum_over_batch_size")
end

Losses.BiTempered = Losses.bi_tempered

local function keypoint_components(graph, labels, predictions, visibility, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  visibility = tf.cast(graph, visibility, visibility.dtype or "bool",
    "float32", name .. "/visibility")
  local difference = tf.sub(graph, predictions, labels,
    name .. "/difference", "float32")
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local distance = tf.sqrt(graph, tf.reduce_sum(graph, squared, { 2 },
    name .. "/squared_sum", "float32", false), name .. "/distance", "float32")
  return difference, squared, distance, visibility
end

local function keypoint_masked_mean(graph, values, mask, name)
  local numerator = tf.reduce_sum(graph, tf.mul(graph, values, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/numerator", "float32",
    false)
  local denominator = tf.reduce_sum(graph, mask, { 0, 1 },
    name .. "/denominator", "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Losses.keypoint_l1(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "keypoint_l1"
  local difference, _, _, mask = keypoint_components(graph, labels,
    predictions, visibility, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local per_keypoint = tf.reduce_mean(graph, absolute, { 2 },
    name .. "/per_keypoint", "float32", false)
  return keypoint_masked_mean(graph, per_keypoint, mask, name)
end

Losses.KeypointL1 = Losses.keypoint_l1

function Losses.keypoint_l2(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "keypoint_l2"
  local _, squared, _, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local per_keypoint = tf.reduce_mean(graph, squared, { 2 },
    name .. "/per_keypoint", "float32", false)
  return keypoint_masked_mean(graph, per_keypoint, mask, name)
end

Losses.KeypointL2 = Losses.keypoint_l2

function Losses.keypoint_distance_loss(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_distance_loss"
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  return keypoint_masked_mean(graph, distance, mask, name)
end

Losses.KeypointDistanceLoss = Losses.keypoint_distance_loss

function Losses.wing_loss(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "wing_loss"
  local wing = options.wing or 1
  local epsilon = options.epsilon or 0.1
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local ratio = tf.div(graph, distance, tf.constant(graph, epsilon,
    name .. "/epsilon_value", "float32"), name .. "/ratio", "float32")
  local argument = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), ratio, name .. "/log_argument", "float32")
  local logarithm = tf.log(graph, argument, name .. "/log", "float32")
  local inside = tf.mul(graph, tf.constant(graph, wing, name .. "/wing",
    "float32"), logarithm, name .. "/inside", "float32")
  local constant = wing - wing * math.log(1 + wing / epsilon)
  local outside = tf.sub(graph, distance, tf.constant(graph, constant,
    name .. "/constant", "float32"), name .. "/outside", "float32")
  local condition = tf.less(graph, distance, tf.constant(graph, wing,
    name .. "/threshold", "float32"), name .. "/within", "float32")
  local values = tf.where(graph, condition, inside, outside,
    name .. "/values", "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.WingLoss = Losses.wing_loss

function Losses.oks_loss(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "oks_loss"
  local scale = options.scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error(name .. " scale must be positive", 3)
  end
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local denominator = tf.constant(graph, 2 * scale * scale,
    name .. "/denominator", "float32")
  local exponent = tf.div(graph, tf.square(graph, distance,
    name .. "/distance_squared", "float32"), denominator, name .. "/exponent",
    "float32")
  local similarity = tf.exp(graph, tf.mul(graph, exponent, tf.constant(graph,
    -1, name .. "/minus_one", "float32"), name .. "/negative", "float32"),
    name .. "/similarity", "float32")
  local mean = keypoint_masked_mean(graph, similarity, mask, name .. "/oks")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_result", "float32"),
    mean, name, "float32")
end

Losses.OKSLoss = Losses.oks_loss

function Losses.keypoint_huber(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "keypoint_huber"
  local delta = options.delta or 1
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5,
    name .. "/half", "float32"), tf.square(graph, distance,
    name .. "/distance_squared", "float32"), name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, distance, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local values = tf.where(graph, tf.less_equal(graph, distance,
    tf.constant(graph, delta, name .. "/threshold", "float32"),
    name .. "/within", "float32"), quadratic, linear, name .. "/values",
    "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.KeypointHuber = Losses.keypoint_huber

function Losses.keypoint_log_cosh(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_log_cosh"
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local exponential = tf.exp(graph, tf.mul(graph, distance, tf.constant(graph,
    -2, name .. "/minus_two", "float32"), name .. "/negative", "float32"),
    name .. "/exponential", "float32")
  local logarithm = tf.log(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), exponential, name .. "/log_argument",
    "float32"), name .. "/log", "float32")
  local values = tf.sub(graph, tf.add(graph, distance, logarithm,
    name .. "/sum", "float32"), tf.constant(graph, math.log(2),
    name .. "/log_two", "float32"), name .. "/values", "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.KeypointLogCosh = Losses.keypoint_log_cosh

function Losses.keypoint_pseudo_huber(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_pseudo_huber"
  local c = options.c or 1
  if type(c) ~= "number" or c <= 0 then
    error(name .. " c must be positive", 3)
  end
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local ratio = tf.div(graph, distance, tf.constant(graph, c, name .. "/c",
    "float32"), name .. "/ratio", "float32")
  local root = tf.sqrt(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), tf.square(graph, ratio, name .. "/ratio_squared",
    "float32"), name .. "/root_argument", "float32"), name .. "/root",
    "float32")
  local values = tf.mul(graph, tf.constant(graph, c * c, name .. "/c_squared",
    "float32"), tf.sub(graph, root, tf.constant(graph, 1, name .. "/one_root",
    "float32"), name .. "/root_difference", "float32"), name .. "/values",
    "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.KeypointPseudoHuber = Losses.keypoint_pseudo_huber

function Losses.keypoint_charbonnier(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_charbonnier"
  local epsilon = options.epsilon or 1e-3
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local squared = tf.add(graph, tf.square(graph, distance,
    name .. "/distance_squared", "float32"), tf.constant(graph, epsilon * epsilon,
    name .. "/epsilon_squared", "float32"), name .. "/root_argument",
    "float32")
  local values = tf.sub(graph, tf.sqrt(graph, squared, name .. "/root",
    "float32"), tf.constant(graph, epsilon, name .. "/epsilon_value",
    "float32"), name .. "/values", "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.KeypointCharbonnier = Losses.keypoint_charbonnier

function Losses.keypoint_geman_mcclure(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_geman_mcclure"
  local sigma = options.sigma or 1
  if type(sigma) ~= "number" or sigma <= 0 then
    error(name .. " sigma must be positive", 3)
  end
  local _, _, distance, mask = keypoint_components(graph, labels, predictions,
    visibility, name)
  local squared = tf.square(graph, distance, name .. "/distance_squared", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 0.5 * sigma * sigma,
    name .. "/scale", "float32"), squared, name .. "/geman_numerator",
    "float32")
  local denominator = tf.add(graph, tf.constant(graph, sigma * sigma,
    name .. "/sigma_squared", "float32"), squared,
    name .. "/geman_denominator", "float32")
  local values = tf.div(graph, numerator, denominator, name .. "/values",
    "float32")
  return keypoint_masked_mean(graph, values, mask, name)
end

Losses.KeypointGemanMcClure = Losses.keypoint_geman_mcclure

local function style_features(graph, features, shape, name)
  shape = shape or features.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires rank-2 features", 3)
  end
  return tf.cast(graph, features, features.dtype or "float32", "float32",
    name .. "/features"), shape
end

function Losses.gram_matrix(graph, features, options)
  options = options or {}
  local name = options.name or "gram_matrix"
  local values, shape = style_features(graph, features, options.input_shape,
    name)
  local gram = tf.matmul(graph, tf.transpose(graph, values, { 1, 0 },
    name .. "/transposed", "float32"), values, name .. "/gram", "float32")
  return tf.div(graph, gram, tf.constant(graph, shape[1],
    name .. "/positions", "float32"), name, "float32")
end

Losses.GramMatrix = Losses.gram_matrix

function Losses.content_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "content_loss"
  local target_values = tf.cast(graph, target, target.dtype or "float32",
    "float32", name .. "/target")
  local prediction_values = tf.cast(graph, prediction,
    prediction.dtype or "float32", "float32", name .. "/prediction")
  local difference = tf.sub(graph, prediction_values, target_values,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.ContentLoss = Losses.content_loss

function Losses.style_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "style_loss"
  local target_gram = Losses.gram_matrix(graph, target,
    { input_shape = options.input_shape, name = name .. "/target_gram" })
  local prediction_gram = Losses.gram_matrix(graph, prediction,
    { input_shape = options.input_shape, name = name .. "/prediction_gram" })
  local difference = tf.sub(graph, prediction_gram, target_gram,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.StyleLoss = Losses.style_loss

function Losses.style_transfer_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "style_transfer_loss"
  local weight = options.style_weight or 1
  local content = Losses.content_loss(graph, target, prediction,
    { name = name .. "/content" })
  local style = Losses.style_loss(graph, target, prediction,
    { input_shape = options.input_shape, name = name .. "/style" })
  return tf.add(graph, content, tf.mul(graph, style, tf.constant(graph, weight,
    name .. "/weight", "float32"), name .. "/weighted_style", "float32"), name,
    "float32")
end

Losses.StyleTransferLoss = Losses.style_transfer_loss

function Losses.color_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "color_loss"
  local target_values = tf.cast(graph, target, target.dtype or "float32",
    "float32", name .. "/target")
  local prediction_values = tf.cast(graph, prediction,
    prediction.dtype or "float32", "float32", name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, target_values, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_values, { 0 },
    name .. "/prediction_mean", "float32", false)
  local difference = tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.ColorLoss = Losses.color_loss

local function softplus(graph, values, name)
  local absolute = tf.abs(graph, values, name .. "/absolute", "float32")
  local negative = tf.mul(graph, absolute, tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/negative", "float32")
  local exponential = tf.exp(graph, negative, name .. "/exponential",
    "float32")
  local logarithm = tf.log(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), exponential, name .. "/log_argument",
    "float32"), name .. "/log", "float32")
  return tf.add(graph, logarithm, tf.maximum(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/positive", "float32"),
    name .. "/softplus", "float32")
end

function Losses.adversarial_loss(graph, labels, logits, options)
  options = options or {}
  local name = options.name or "adversarial_loss"
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  logits = tf.cast(graph, logits, logits.dtype or "float32", "float32",
    name .. "/logits")
  local losses = stable_bce(graph, logits, labels, name)
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.AdversarialLoss = Losses.adversarial_loss

function Losses.generator_loss(graph, fake_logits, options)
  options = options or {}
  local name = options.name or "generator_loss"
  local values = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local negative = tf.mul(graph, values, tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/negative", "float32")
  local losses = softplus(graph, negative, name .. "/softplus")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.GeneratorLoss = Losses.generator_loss

function Losses.discriminator_loss(graph, real_logits, fake_logits, options)
  options = options or {}
  local name = options.name or "discriminator_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_loss = softplus(graph, tf.mul(graph, real, tf.constant(graph, -1,
    name .. "/minus_one_real", "float32"), name .. "/negative_real",
    "float32"), name .. "/real_softplus")
  local fake_loss = softplus(graph, fake, name .. "/fake_softplus")
  local combined = tf.add(graph, tf.reduce_mean(graph, real_loss, { 0 },
    name .. "/real_mean", "float32", false), tf.reduce_mean(graph, fake_loss,
    { 0 }, name .. "/fake_mean", "float32", false), name .. "/combined",
    "float32")
  return tf.mul(graph, combined, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.DiscriminatorLoss = Losses.discriminator_loss

function Losses.wasserstein_loss(graph, real_logits, fake_logits, options)
  options = options or {}
  local name = options.name or "wasserstein_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_mean = tf.reduce_mean(graph, real, { 0 }, name .. "/real_mean",
    "float32", false)
  local fake_mean = tf.reduce_mean(graph, fake, { 0 }, name .. "/fake_mean",
    "float32", false)
  return tf.sub(graph, fake_mean, real_mean, name, "float32")
end

Losses.WassersteinLoss = Losses.wasserstein_loss

function Losses.hinge_gan_loss(graph, real_logits, fake_logits, options)
  options = options or {}
  local name = options.name or "hinge_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_loss = tf.maximum(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_real", "float32"), real, name .. "/real_difference",
    "float32"), tf.constant(graph, 0, name .. "/zero_real", "float32"),
    name .. "/real_hinge", "float32")
  local fake_loss = tf.maximum(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one_fake", "float32"), fake, name .. "/fake_sum", "float32"),
    tf.constant(graph, 0, name .. "/zero_fake", "float32"),
    name .. "/fake_hinge", "float32")
  local combined = tf.add(graph, tf.reduce_mean(graph, real_loss, { 0 },
    name .. "/real_mean", "float32", false), tf.reduce_mean(graph, fake_loss,
    { 0 }, name .. "/fake_mean", "float32", false), name .. "/combined",
    "float32")
  return tf.mul(graph, combined, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.HingeGANLoss = Losses.hinge_gan_loss

function Losses.least_squares_generator_loss(graph, fake_logits, options)
  options = options or {}
  local name = options.name or "least_squares_generator_loss"
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local difference = tf.sub(graph, fake, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/difference", "float32")
  local losses = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.mul(graph, tf.reduce_mean(graph, losses, { 0 },
    name .. "/mean", "float32", false), tf.constant(graph, 0.5,
    name .. "/half", "float32"), name, "float32")
end

Losses.LeastSquaresGeneratorLoss = Losses.least_squares_generator_loss

function Losses.least_squares_discriminator_loss(graph, real_logits,
    fake_logits, options)
  options = options or {}
  local name = options.name or "least_squares_discriminator_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_difference = tf.sub(graph, real, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/real_difference", "float32")
  local real_loss = tf.square(graph, real_difference,
    name .. "/real_squared", "float32")
  local fake_loss = tf.square(graph, fake, name .. "/fake_squared", "float32")
  local combined = tf.add(graph, tf.reduce_mean(graph, real_loss, { 0 },
    name .. "/real_mean", "float32", false), tf.reduce_mean(graph, fake_loss,
    { 0 }, name .. "/fake_mean", "float32", false), name .. "/combined",
    "float32")
  return tf.mul(graph, combined, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.LeastSquaresDiscriminatorLoss =
  Losses.least_squares_discriminator_loss

local function relativistic_terms(graph, real, fake, name)
  local real_mean = tf.reduce_mean(graph, real, { 0 }, name .. "/real_mean",
    "float32", false)
  local fake_mean = tf.reduce_mean(graph, fake, { 0 }, name .. "/fake_mean",
    "float32", false)
  return real_mean, fake_mean
end

function Losses.relativistic_generator_loss(graph, real_logits, fake_logits,
    options)
  options = options or {}
  local name = options.name or "relativistic_generator_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_mean, fake_mean = relativistic_terms(graph, real, fake, name)
  local real_difference = tf.sub(graph, tf.sub(graph, real, fake_mean,
    name .. "/real_fake_mean", "float32"), tf.constant(graph, -1,
    name .. "/minus_one_real", "float32"), name .. "/real_difference",
    "float32")
  local fake_difference = tf.sub(graph, tf.add(graph, fake, real_mean,
    name .. "/fake_real_mean", "float32"), tf.constant(graph, 1,
    name .. "/one_fake", "float32"), name .. "/fake_difference", "float32")
  local combined = tf.add(graph, tf.reduce_mean(graph, tf.square(graph,
    real_difference, name .. "/real_squared", "float32"), { 0 },
    name .. "/real_loss", "float32", false), tf.reduce_mean(graph, tf.square(
    graph, fake_difference, name .. "/fake_squared", "float32"), { 0 },
    name .. "/fake_loss", "float32", false), name .. "/combined", "float32")
  return tf.mul(graph, combined, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.RelativisticGeneratorLoss = Losses.relativistic_generator_loss

function Losses.relativistic_discriminator_loss(graph, real_logits,
    fake_logits, options)
  options = options or {}
  local name = options.name or "relativistic_discriminator_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_mean, fake_mean = relativistic_terms(graph, real, fake, name)
  local real_difference = tf.sub(graph, tf.sub(graph, real, fake_mean,
    name .. "/real_fake_mean", "float32"), tf.constant(graph, 1,
    name .. "/one_real", "float32"), name .. "/real_difference", "float32")
  local fake_difference = tf.sub(graph, tf.add(graph, fake, real_mean,
    name .. "/fake_real_mean", "float32"), tf.constant(graph, -1,
    name .. "/minus_one_fake", "float32"), name .. "/fake_difference",
    "float32")
  local combined = tf.add(graph, tf.reduce_mean(graph, tf.square(graph,
    real_difference, name .. "/real_squared", "float32"), { 0 },
    name .. "/real_loss", "float32", false), tf.reduce_mean(graph, tf.square(
    graph, fake_difference, name .. "/fake_squared", "float32"), { 0 },
    name .. "/fake_loss", "float32", false), name .. "/combined", "float32")
  return tf.mul(graph, combined, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.RelativisticDiscriminatorLoss =
  Losses.relativistic_discriminator_loss

function Losses.boundary_equilibrium_loss(graph, real_logits, fake_logits,
    options)
  options = options or {}
  local name = options.name or "boundary_equilibrium_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local difference = tf.sub(graph, real, fake, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.BoundaryEquilibriumLoss = Losses.boundary_equilibrium_loss

function Losses.feature_matching_loss(graph, real_features, fake_features,
    options)
  options = options or {}
  local name = options.name or "feature_matching_loss"
  local real = tf.cast(graph, real_features, real_features.dtype or "float32",
    "float32", name .. "/real_features")
  local fake = tf.cast(graph, fake_features, fake_features.dtype or "float32",
    "float32", name .. "/fake_features")
  local real_mean = tf.reduce_mean(graph, real, { 0 }, name .. "/real_mean",
    "float32", false)
  local fake_mean = tf.reduce_mean(graph, fake, { 0 }, name .. "/fake_mean",
    "float32", false)
  local difference = tf.sub(graph, fake_mean, real_mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.FeatureMatchingLoss = Losses.feature_matching_loss

function Losses.dragan_loss(graph, real_logits, fake_logits, options)
  options = options or {}
  local name = options.name or "dragan_loss"
  local consistency = options.consistency or 0
  local adversarial = Losses.adversarial_loss(graph, tf.constant(graph, 1,
    name .. "/real_label", "float32"), real_logits,
    { name = name .. "/real_adversarial" })
  local fake_labels = tf.constant(graph, 0, name .. "/fake_label", "float32")
  local fake_adversarial = Losses.adversarial_loss(graph, fake_labels,
    fake_logits, { name = name .. "/fake_adversarial" })
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local difference = tf.sub(graph, real, fake, name .. "/difference",
    "float32")
  local consistency_loss = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/consistency", "float32",
    false)
  return tf.add(graph, tf.add(graph, adversarial, fake_adversarial,
    name .. "/adversarial_total", "float32"), tf.mul(graph, consistency_loss,
    tf.constant(graph, consistency, name .. "/consistency_weight", "float32"),
    name .. "/weighted_consistency", "float32"), name, "float32")
end

Losses.DRAGANLoss = Losses.dragan_loss

function Losses.wasserstein_generator_loss(graph, fake_logits, options)
  options = options or {}
  local name = options.name or "wasserstein_generator_loss"
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local mean = tf.reduce_mean(graph, fake, { 0 }, name .. "/mean", "float32",
    false)
  return tf.mul(graph, mean, tf.constant(graph, -1, name .. "/minus_one",
    "float32"), name, "float32")
end

Losses.WassersteinGeneratorLoss = Losses.wasserstein_generator_loss

function Losses.wasserstein_discriminator_loss(graph, real_logits, fake_logits,
    options)
  options = options or {}
  local name = options.name or "wasserstein_discriminator_loss"
  local real = tf.cast(graph, real_logits, real_logits.dtype or "float32",
    "float32", name .. "/real_logits")
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local real_mean = tf.reduce_mean(graph, real, { 0 }, name .. "/real_mean",
    "float32", false)
  local fake_mean = tf.reduce_mean(graph, fake, { 0 }, name .. "/fake_mean",
    "float32", false)
  return tf.sub(graph, real_mean, fake_mean, name, "float32")
end

Losses.WassersteinDiscriminatorLoss =
  Losses.wasserstein_discriminator_loss

function Losses.non_saturating_generator_loss(graph, fake_logits, options)
  options = options or {}
  local name = options.name or "non_saturating_generator_loss"
  local fake = tf.cast(graph, fake_logits, fake_logits.dtype or "float32",
    "float32", name .. "/fake_logits")
  local labels = tf.constant(graph, 1, name .. "/label", "float32")
  local losses = stable_bce(graph, fake, labels, name)
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.NonSaturatingGeneratorLoss = Losses.non_saturating_generator_loss

local function image_difference(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return tf.sub(graph, prediction, target, name .. "/difference", "float32")
end

function Losses.cycle_consistency_loss(graph, original, reconstructed, options)
  options = options or {}
  local name = options.name or "cycle_consistency_loss"
  local difference = image_difference(graph, original, reconstructed, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1, 2 }, name, "float32", false)
end

Losses.CycleConsistencyLoss = Losses.cycle_consistency_loss

function Losses.identity_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "identity_loss"
  local difference = image_difference(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1, 2 }, name, "float32", false)
end

Losses.IdentityLoss = Losses.identity_loss

function Losses.perceptual_loss(graph, target_features, prediction_features,
    options)
  options = options or {}
  local name = options.name or "perceptual_loss"
  local target = tf.cast(graph, target_features,
    target_features.dtype or "float32", "float32", name .. "/target_features")
  local prediction = tf.cast(graph, prediction_features,
    prediction_features.dtype or "float32", "float32",
    name .. "/prediction_features")
  local difference = tf.sub(graph, prediction, target,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.PerceptualLoss = Losses.perceptual_loss

function Losses.feature_consistency_loss(graph, target_features,
    prediction_features, options)
  options = options or {}
  local name = options.name or "feature_consistency_loss"
  local target = tf.cast(graph, target_features,
    target_features.dtype or "float32", "float32", name .. "/target_features")
  local prediction = tf.cast(graph, prediction_features,
    prediction_features.dtype or "float32", "float32",
    name .. "/prediction_features")
  local difference = tf.sub(graph, prediction, target,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.abs(graph, difference,
    name .. "/absolute", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.FeatureConsistencyLoss = Losses.feature_consistency_loss

function Losses.cycle_gan_loss(graph, original, reconstructed, target,
    identity_prediction, options)
  options = options or {}
  local name = options.name or "cycle_gan_loss"
  local cycle_weight = options.cycle_weight or 10
  local identity_weight = options.identity_weight or 5
  local cycle = Losses.cycle_consistency_loss(graph, original, reconstructed,
    { name = name .. "/cycle" })
  local identity = Losses.identity_loss(graph, target, identity_prediction,
    { name = name .. "/identity" })
  local weighted_cycle = tf.mul(graph, cycle, tf.constant(graph, cycle_weight,
    name .. "/cycle_weight", "float32"), name .. "/weighted_cycle", "float32")
  local weighted_identity = tf.mul(graph, identity, tf.constant(graph,
    identity_weight, name .. "/identity_weight", "float32"),
    name .. "/weighted_identity", "float32")
  return tf.add(graph, weighted_cycle, weighted_identity, name, "float32")
end

Losses.CycleGANLoss = Losses.cycle_gan_loss

local function depth_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return target, prediction, tf.sub(graph, prediction, target,
    name .. "/difference", "float32")
end

function Losses.depth_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "depth_l1"
  local _, _, difference = depth_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, absolute, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Losses.DepthL1 = Losses.depth_l1

function Losses.depth_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "depth_l2"
  local _, _, difference = depth_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, squared, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Losses.DepthL2 = Losses.depth_l2

function Losses.berhu(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "berhu"
  local threshold = options.threshold or 0.2
  local _, _, difference = depth_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.div(graph, tf.add(graph, tf.square(graph, absolute,
    name .. "/squared", "float32"), tf.constant(graph, threshold * threshold,
    name .. "/threshold_squared", "float32"), name .. "/quadratic_sum",
    "float32"), tf.constant(graph, 2 * threshold, name .. "/twice_threshold",
    "float32"), name .. "/quadratic", "float32")
  local values = tf.where(graph, tf.less_equal(graph, absolute,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), absolute, quadratic, name .. "/values",
    "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Losses.BerHu = Losses.berhu

local function log_depth_difference(graph, target, prediction, name)
  local target_values, prediction_values = depth_values(graph, target,
    prediction, name)
  local target_log = tf.log(graph, tf.maximum(graph, target_values,
    tf.constant(graph, 1e-7, name .. "/target_epsilon", "float32"),
    name .. "/target_safe", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.maximum(graph, prediction_values,
    tf.constant(graph, 1e-7, name .. "/prediction_epsilon", "float32"),
    name .. "/prediction_safe", "float32"), name .. "/prediction_log",
    "float32")
  return tf.sub(graph, prediction_log, target_log, name .. "/log_difference",
    "float32")
end

function Losses.silog(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "silog"
  local lambda = options.lambda or 0.5
  local difference = log_depth_difference(graph, target, prediction, name)
  local flat = Ops.flatten(graph, difference, name .. "/flat", "float32")
  local squared_mean = tf.reduce_mean(graph, tf.square(graph, flat,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_mean", "float32",
    false)
  local mean = tf.reduce_mean(graph, flat, { 0 }, name .. "/mean", "float32",
    false)
  local penalty = tf.mul(graph, tf.square(graph, mean, name .. "/mean_squared",
    "float32"), tf.constant(graph, lambda, name .. "/lambda", "float32"),
    name .. "/penalty", "float32")
  return tf.sub(graph, squared_mean, penalty, name, "float32")
end

Losses.SILog = Losses.silog

function Losses.scale_invariant_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "scale_invariant_loss"
  local difference = log_depth_difference(graph, target, prediction, name)
  local flat = Ops.flatten(graph, difference, name .. "/flat", "float32")
  local squared_mean = tf.reduce_mean(graph, tf.square(graph, flat,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_mean", "float32",
    false)
  local mean = tf.reduce_mean(graph, flat, { 0 }, name .. "/mean", "float32",
    false)
  return tf.sub(graph, squared_mean, tf.square(graph, mean,
    name .. "/mean_squared", "float32"), name, "float32")
end

Losses.ScaleInvariantLoss = Losses.scale_invariant_loss

local function flow_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function flow_loss_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, prediction, target,
    name .. "/difference", "float32")
  local endpoint = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 1 },
    name .. "/difference_sum", "float32", false), name .. "/endpoint",
    "float32")
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    prediction, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local dot = tf.reduce_sum(graph, tf.mul(graph, target, prediction,
    name .. "/dot_product", "float32"), { 1 }, name .. "/dot", "float32",
    false)
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local cosines = tf.div(graph, dot, denominator, name .. "/cosine", "float32")
  cosines = tf.maximum(graph, tf.minimum(graph, cosines, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_max", "float32")
  return difference, endpoint, target_norm, prediction_norm, cosines
end

function Losses.flow_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "flow_l1"
  local difference = flow_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, absolute, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Losses.FlowL1 = Losses.flow_l1

function Losses.flow_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "flow_l2"
  local difference = flow_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, squared, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Losses.FlowL2 = Losses.flow_l2

function Losses.endpoint_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "endpoint_loss"
  local _, endpoint = flow_loss_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, endpoint, { 0 }, name, "float32", false)
end

Losses.EndpointLoss = Losses.endpoint_loss

function Losses.angular_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "angular_loss"
  local _, _, _, _, cosines = flow_loss_values(graph, target, prediction, name)
  local angle = flow_acos(graph, cosines, name .. "/angle")
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Losses.AngularLoss = Losses.angular_loss

function Losses.flow_magnitude_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "flow_magnitude_loss"
  local _, _, target_norm, prediction_norm = flow_loss_values(graph, target,
    prediction, name)
  local difference = tf.abs(graph, tf.sub(graph, prediction_norm, target_norm,
    name .. "/magnitude_difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Losses.FlowMagnitudeLoss = Losses.flow_magnitude_loss

local function pointcloud_distances(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local target_expanded = tf.expand_dims(graph, target, 1,
    name .. "/target_expanded", "float32")
  local prediction_expanded = tf.expand_dims(graph, prediction, 0,
    name .. "/prediction_expanded", "float32")
  local difference = tf.sub(graph, prediction_expanded, target_expanded,
    name .. "/difference", "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 2 },
    name .. "/squared_sum", "float32", false), name .. "/distances",
    "float32")
  local target_min = tf.reduce_min(graph, distances, { 1 },
    name .. "/target_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, distances, { 0 },
    name .. "/prediction_min", "float32", false)
  return target, prediction, target_min, prediction_min
end

function Losses.chamfer_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "chamfer_distance"
  local _, _, target_min, prediction_min = pointcloud_distances(graph, target,
    prediction, name)
  local total = tf.add(graph, tf.reduce_mean(graph, target_min, { 0 },
    name .. "/target_mean", "float32", false), tf.reduce_mean(graph,
    prediction_min, { 0 }, name .. "/prediction_mean", "float32", false),
    name .. "/total", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.ChamferDistance = Losses.chamfer_distance

function Losses.nearest_neighbor_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "nearest_neighbor_distance"
  local _, _, _, prediction_min = pointcloud_distances(graph, target,
    prediction, name)
  return tf.reduce_mean(graph, prediction_min, { 0 }, name, "float32", false)
end

Losses.NearestNeighborDistance = Losses.nearest_neighbor_distance

function Losses.earth_mover_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "earth_mover_distance"
  local _, _, target_min = pointcloud_distances(graph, target, prediction,
    name)
  return tf.reduce_mean(graph, target_min, { 0 }, name, "float32", false)
end

Losses.EarthMoverDistance = Losses.earth_mover_distance

function Losses.pointcloud_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "pointcloud_l1"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, tf.reduce_sum(graph, difference, { 1 },
    name .. "/per_point", "float32", false), { 0 }, name, "float32", false)
end

Losses.PointCloudL1 = Losses.pointcloud_l1

function Losses.pointcloud_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "pointcloud_l2"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 1 }, name .. "/per_point",
    "float32", false), { 0 }, name, "float32", false)
end

Losses.PointCloudL2 = Losses.pointcloud_l2

function Losses.translation_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "translation_loss"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.TranslationLoss = Losses.translation_loss

function Losses.rotation_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_loss"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.RotationLoss = Losses.rotation_loss

function Losses.scale_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "scale_loss"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.ScaleLoss = Losses.scale_loss

function Losses.pose_loss(graph, target_translation, predicted_translation,
    target_rotation, predicted_rotation, options)
  options = options or {}
  local name = options.name or "pose_loss"
  local rotation_weight = options.rotation_weight or 1
  local translation = Losses.translation_loss(graph, target_translation,
    predicted_translation, { name = name .. "/translation" })
  local rotation = Losses.rotation_loss(graph, target_rotation,
    predicted_rotation, { name = name .. "/rotation" })
  return tf.add(graph, translation, tf.mul(graph, rotation, tf.constant(graph,
    rotation_weight, name .. "/rotation_weight", "float32"),
    name .. "/weighted_rotation", "float32"), name, "float32")
end

Losses.PoseLoss = Losses.pose_loss

function Losses.registration_loss(graph, target_translation,
    predicted_translation, target_rotation, predicted_rotation, target_scale,
    predicted_scale, options)
  options = options or {}
  local name = options.name or "registration_loss"
  local scale_weight = options.scale_weight or 1
  local pose = Losses.pose_loss(graph, target_translation,
    predicted_translation, target_rotation, predicted_rotation,
    { rotation_weight = options.rotation_weight, name = name .. "/pose" })
  local scale = Losses.scale_loss(graph, target_scale, predicted_scale,
    { name = name .. "/scale" })
  return tf.add(graph, pose, tf.mul(graph, scale, tf.constant(graph,
    scale_weight, name .. "/scale_weight", "float32"),
    name .. "/weighted_scale", "float32"), name, "float32")
end

Losses.RegistrationLoss = Losses.registration_loss

local function normal_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function normal_loss_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    prediction, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local dot = tf.reduce_sum(graph, tf.mul(graph, target, prediction,
    name .. "/dot_product", "float32"), { 1 }, name .. "/dot", "float32",
    false)
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local cosines = tf.div(graph, dot, denominator, name .. "/cosine", "float32")
  cosines = tf.maximum(graph, tf.minimum(graph, cosines, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_max", "float32")
  return cosines, tf.sub(graph, prediction, target, name .. "/difference",
    "float32")
end

function Losses.normal_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_cosine_loss"
  local cosines = normal_loss_values(graph, target, prediction, name)
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss",
    "float32"), cosines, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.NormalCosineLoss = Losses.normal_cosine_loss

function Losses.normal_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_l1"
  local _, difference = normal_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/l1_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Losses.NormalL1 = Losses.normal_l1

function Losses.normal_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_l2"
  local _, difference = normal_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0, 1 }, name, "float32", false)
end

Losses.NormalL2 = Losses.normal_l2

function Losses.normal_angular_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_angular_loss"
  local cosines = normal_loss_values(graph, target, prediction, name)
  local angle = normal_acos(graph, cosines, name .. "/angle")
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Losses.NormalAngularLoss = Losses.normal_angular_loss

function Losses.normal_consistency_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_consistency_loss"
  local cosines = normal_loss_values(graph, target, prediction, name)
  local losses = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_consistency", "float32"), tf.abs(graph, cosines,
    name .. "/absolute_cosine", "float32"), name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.NormalConsistencyLoss = Losses.normal_consistency_loss

local function mesh_loss_vertex(graph, faces, index, suffix, name)
  local selected = tf.gather(graph, faces, tf.constant(graph, { index },
    name .. "/index_" .. suffix, "int32"), 1, name .. "/selected_" .. suffix,
    "float32", "int32")
  return tf.reshape(graph, selected, { -1, 3 }, name .. "/vertex_" .. suffix,
    "float32")
end

local function mesh_loss_lengths(graph, vertices, faces, name)
  vertices = tf.cast(graph, vertices, vertices.dtype or "float32", "float32",
    name .. "/vertices")
  faces = tf.cast(graph, faces, faces.dtype or "int32", "int32",
    name .. "/faces")
  local gathered = tf.gather(graph, vertices, faces, 0, name .. "/gather",
    "float32", "int32")
  local first = mesh_loss_vertex(graph, gathered, 0, "first", name)
  local second = mesh_loss_vertex(graph, gathered, 1, "second", name)
  local third = mesh_loss_vertex(graph, gathered, 2, "third", name)
  local first_edge = tf.sub(graph, second, first, name .. "/first_edge",
    "float32")
  local second_edge = tf.sub(graph, third, second, name .. "/second_edge",
    "float32")
  local third_edge = tf.sub(graph, first, third, name .. "/third_edge",
    "float32")
  local function length(edge, suffix)
    return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, edge,
      name .. "/" .. suffix .. "_squared", "float32"), { 1 },
      name .. "/" .. suffix .. "_sum", "float32", false),
      name .. "/" .. suffix .. "_length", "float32")
  end
  return tf.stack(graph, { length(first_edge, "first"),
    length(second_edge, "second"), length(third_edge, "third") }, 1,
    name .. "/lengths", "float32")
end

local function mesh_loss_areas(graph, lengths, name)
  local first = tf.gather(graph, lengths, tf.constant(graph, { 0 },
    name .. "/first_index", "int32"), 1, name .. "/first", "float32", "int32")
  local second = tf.gather(graph, lengths, tf.constant(graph, { 1 },
    name .. "/second_index", "int32"), 1, name .. "/second", "float32",
    "int32")
  local third = tf.gather(graph, lengths, tf.constant(graph, { 2 },
    name .. "/third_index", "int32"), 1, name .. "/third", "float32", "int32")
  local semi = tf.mul(graph, tf.add(graph, tf.add(graph, first, second,
    name .. "/length_sum", "float32"), third, name .. "/area_perimeter",
    "float32"), tf.constant(graph, 0.5, name .. "/half", "float32"),
    name .. "/semi", "float32")
  local product = tf.mul(graph, tf.mul(graph, semi, tf.sub(graph, semi, first,
    name .. "/first_difference", "float32"), name .. "/first_product",
    "float32"), tf.mul(graph, tf.sub(graph, semi, second,
    name .. "/second_difference", "float32"), tf.sub(graph, semi, third,
    name .. "/third_difference", "float32"), name .. "/remaining_product",
    "float32"), name .. "/product", "float32")
  product = tf.maximum(graph, product, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/safe_product", "float32")
  return tf.sqrt(graph, product, name .. "/area", "float32")
end

function Losses.mesh_edge_length_loss(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_edge_length_loss"
  local lengths = mesh_loss_lengths(graph, vertices, faces, name)
  return tf.reduce_mean(graph, tf.square(graph, lengths,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MeshEdgeLengthLoss = Losses.mesh_edge_length_loss

function Losses.mesh_face_area_loss(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_face_area_loss"
  local lengths = mesh_loss_lengths(graph, vertices, faces, name)
  local areas = mesh_loss_areas(graph, lengths, name)
  return tf.reduce_mean(graph, tf.square(graph, areas,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MeshFaceAreaLoss = Losses.mesh_face_area_loss

function Losses.mesh_perimeter_loss(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_perimeter_loss"
  local lengths = mesh_loss_lengths(graph, vertices, faces, name)
  local perimeters = tf.reduce_sum(graph, lengths, { 1 },
    name .. "/perimeters", "float32", false)
  return tf.reduce_mean(graph, tf.square(graph, perimeters,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.MeshPerimeterLoss = Losses.mesh_perimeter_loss

function Losses.mesh_aspect_ratio_loss(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_aspect_ratio_loss"
  local lengths = mesh_loss_lengths(graph, vertices, faces, name)
  local maximum = tf.reduce_max(graph, lengths, { 1 },
    name .. "/maximum", "float32", false)
  local minimum = tf.maximum(graph, tf.reduce_min(graph, lengths, { 1 },
    name .. "/minimum", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_minimum", "float32")
  local ratios = tf.div(graph, maximum, minimum, name .. "/ratios", "float32")
  return tf.reduce_mean(graph, tf.square(graph, ratios,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.MeshAspectRatioLoss = Losses.mesh_aspect_ratio_loss

function Losses.mesh_surface_area_loss(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_surface_area_loss"
  local lengths = mesh_loss_lengths(graph, vertices, faces, name)
  local areas = mesh_loss_areas(graph, lengths, name)
  local total = tf.reduce_sum(graph, areas, { 0, 1 }, name .. "/total",
    "float32", false)
  return tf.square(graph, total, name, "float32")
end

Losses.MeshSurfaceAreaLoss = Losses.mesh_surface_area_loss

local function box3d_components(graph, boxes, name)
  boxes = tf.cast(graph, boxes, boxes.dtype or "float32", "float32",
    name .. "/boxes")
  local centers = tf.gather(graph, boxes, tf.constant(graph, { 0, 1, 2 },
    name .. "/center_indices", "int32"), 1, name .. "/centers", "float32",
    "int32")
  local sizes = tf.gather(graph, boxes, tf.constant(graph, { 3, 4, 5 },
    name .. "/size_indices", "int32"), 1, name .. "/sizes", "float32", "int32")
  local heading = tf.gather(graph, boxes, tf.constant(graph, { 6 },
    name .. "/heading_index", "int32"), 1, name .. "/heading_column",
    "float32", "int32")
  heading = tf.reshape(graph, heading, { -1 }, name .. "/heading", "float32")
  return centers, sizes, heading
end

function Losses.box3d_center_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_loss"
  local target_centers = box3d_components(graph, target, name .. "/target")
  local prediction_centers = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.Box3DCenterLoss = Losses.box3d_center_loss

function Losses.box3d_size_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_size_loss"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_sizes, target_sizes,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.Box3DSizeLoss = Losses.box3d_size_loss

function Losses.box3d_heading_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_heading_loss"
  local _, _, target_heading = box3d_components(graph, target,
    name .. "/target")
  local _, _, prediction_heading = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_heading, target_heading,
    name .. "/difference", "float32")
  local desc = graph:new_operation("Cos", name .. "/cosine")
  desc:add_input(difference)
  desc:set_type("T", "float32")
  local heading_cosine = desc:finish()
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), heading_cosine, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.Box3DHeadingLoss = Losses.box3d_heading_loss

function Losses.box3d_volume_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_volume_loss"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  local difference = tf.sub(graph, prediction_volume, target_volume,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.Box3DVolumeLoss = Losses.box3d_volume_loss

function Losses.box3d_distance_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_distance_loss"
  local target_centers = box3d_components(graph, target, name .. "/target")
  local prediction_centers = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 1 },
    name .. "/squared_sum", "float32", false), name .. "/distances",
    "float32")
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Losses.Box3DDistanceLoss = Losses.box3d_distance_loss

local function box3d_loss_size_axis(graph, sizes, index, name)
  return tf.gather(graph, sizes, tf.constant(graph, { index },
    name .. "/index", "int32"), 1, name .. "/axis", "float32", "int32")
end

local function box3d_loss_surface_area(graph, sizes, name)
  local width = box3d_loss_size_axis(graph, sizes, 0, name .. "/width")
  local length = box3d_loss_size_axis(graph, sizes, 1, name .. "/length")
  local height = box3d_loss_size_axis(graph, sizes, 2, name .. "/height")
  local first = tf.mul(graph, width, length, name .. "/width_length",
    "float32")
  local second = tf.mul(graph, width, height, name .. "/width_height",
    "float32")
  local third = tf.mul(graph, length, height, name .. "/length_height",
    "float32")
  local total = tf.add(graph, tf.add(graph, first, second,
    name .. "/first_sum", "float32"), third, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 2, name .. "/two", "float32"),
    name .. "/surface_area", "float32")
end

function Losses.box3d_surface_area_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_surface_area_loss"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local target_area = box3d_loss_surface_area(graph, target_sizes,
    name .. "/target")
  local prediction_area = box3d_loss_surface_area(graph, prediction_sizes,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_area, target_area,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.Box3DSurfaceAreaLoss = Losses.box3d_surface_area_loss

function Losses.box3d_diagonal_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diagonal_loss"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local target_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target_sizes, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_diagonal",
    "float32")
  local prediction_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(
    graph, prediction_sizes, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false),
    name .. "/prediction_diagonal", "float32")
  local difference = tf.sub(graph, prediction_diagonal, target_diagonal,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.Box3DDiagonalLoss = Losses.box3d_diagonal_loss

function Losses.box3d_aspect_ratio_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_aspect_ratio_loss"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local target_ratio = tf.div(graph, tf.reduce_max(graph, target_sizes, { 1 },
    name .. "/target_maximum", "float32", false), tf.maximum(graph,
    tf.reduce_min(graph, target_sizes, { 1 }, name .. "/target_minimum",
      "float32", false), tf.constant(graph, 1e-12, name .. "/target_epsilon",
      "float32"), name .. "/target_safe", "float32"), name .. "/target_ratio",
    "float32")
  local prediction_ratio = tf.div(graph, tf.reduce_max(graph, prediction_sizes,
    { 1 }, name .. "/prediction_maximum", "float32", false), tf.maximum(graph,
    tf.reduce_min(graph, prediction_sizes, { 1 },
      name .. "/prediction_minimum", "float32", false), tf.constant(graph,
      1e-12, name .. "/prediction_epsilon", "float32"),
    name .. "/prediction_safe", "float32"), name .. "/prediction_ratio",
    "float32")
  local difference = tf.sub(graph, prediction_ratio, target_ratio,
    name .. "/difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.Box3DAspectRatioLoss = Losses.box3d_aspect_ratio_loss

function Losses.box3d_center_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_l1"
  local target_centers = box3d_components(graph, target, name .. "/target")
  local prediction_centers = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, prediction_centers,
    target_centers, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Losses.Box3DCenterL1 = Losses.box3d_center_l1

function Losses.box3d_size_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_size_l1"
  local _, target_sizes = box3d_components(graph, target, name .. "/target")
  local _, prediction_sizes = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, prediction_sizes,
    target_sizes, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Losses.Box3DSizeL1 = Losses.box3d_size_l1

local function box3d_overlap_terms(graph, target, prediction, name)
  local target_centers, target_sizes = box3d_components(graph, target,
    name .. "/target")
  local prediction_centers, prediction_sizes = box3d_components(graph,
    prediction, name .. "/prediction")
  local target_half = tf.mul(graph, target_sizes, tf.constant(graph, 0.5,
    name .. "/target_half", "float32"), name .. "/target_half_sizes",
    "float32")
  local prediction_half = tf.mul(graph, prediction_sizes, tf.constant(graph,
    0.5, name .. "/prediction_half", "float32"),
    name .. "/prediction_half_sizes", "float32")
  local target_high = tf.add(graph, target_centers, target_half,
    name .. "/target_high", "float32")
  local prediction_high = tf.add(graph, prediction_centers, prediction_half,
    name .. "/prediction_high", "float32")
  local target_low = tf.sub(graph, target_centers, target_half,
    name .. "/target_low", "float32")
  local prediction_low = tf.sub(graph, prediction_centers, prediction_half,
    name .. "/prediction_low", "float32")
  local high = tf.minimum(graph, target_high, prediction_high,
    name .. "/high", "float32")
  local low = tf.maximum(graph, target_low, prediction_low, name .. "/low",
    "float32")
  local overlap = tf.maximum(graph, tf.sub(graph, high, low,
    name .. "/overlap_difference", "float32"), tf.constant(graph, 0,
    name .. "/overlap_zero", "float32"), name .. "/overlap", "float32")
  local intersection = tf.reduce_prod(graph, overlap, { 1 },
    name .. "/intersection", "float32", false)
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  local union = tf.sub(graph, tf.add(graph, target_volume, prediction_volume,
    name .. "/volume_sum", "float32"), intersection, name .. "/union",
    "float32")
  local enclosing_high = tf.maximum(graph, target_high, prediction_high,
    name .. "/enclosing_high", "float32")
  local enclosing_low = tf.minimum(graph, target_low, prediction_low,
    name .. "/enclosing_low", "float32")
  local enclosing_size = tf.sub(graph, enclosing_high, enclosing_low,
    name .. "/enclosing_size", "float32")
  local enclosing_volume = tf.reduce_prod(graph, enclosing_size, { 1 },
    name .. "/enclosing_volume", "float32", false)
  local center_difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/center_difference", "float32")
  local center_squared = tf.reduce_sum(graph, tf.square(graph,
    center_difference, name .. "/center_squared", "float32"), { 1 },
    name .. "/center_squared_sum", "float32", false)
  local enclosing_diagonal_squared = tf.reduce_sum(graph, tf.square(graph,
    enclosing_size, name .. "/enclosing_squared", "float32"), { 1 },
    name .. "/enclosing_squared_sum", "float32", false)
  return intersection, union, enclosing_volume, center_squared,
    enclosing_diagonal_squared
end

local function safe_box3d_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name .. "/ratio", "float32")
end

function Losses.box3d_iou_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_loss"
  local intersection, union = box3d_overlap_terms(graph, target, prediction,
    name)
  local iou = safe_box3d_ratio(graph, intersection, union, name .. "/iou")
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), iou, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.Box3DIoULoss = Losses.box3d_iou_loss

function Losses.box3d_giou_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_giou_loss"
  local intersection, union, enclosing = box3d_overlap_terms(graph, target,
    prediction, name)
  local iou = safe_box3d_ratio(graph, intersection, union, name .. "/iou")
  local enclosing_ratio = safe_box3d_ratio(graph, tf.sub(graph, enclosing,
    union, name .. "/difference", "float32"), enclosing, name .. "/enclosing")
  local giou = tf.sub(graph, iou, enclosing_ratio, name .. "/giou", "float32")
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), giou, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.Box3DGIoULoss = Losses.box3d_giou_loss

function Losses.box3d_diou_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diou_loss"
  local intersection, union, _, center_squared, diagonal_squared =
    box3d_overlap_terms(graph, target, prediction, name)
  local iou = safe_box3d_ratio(graph, intersection, union, name .. "/iou")
  local distance_ratio = safe_box3d_ratio(graph, center_squared,
    diagonal_squared, name .. "/distance")
  local diou = tf.sub(graph, iou, distance_ratio, name .. "/diou", "float32")
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), diou, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.Box3DDIoULoss = Losses.box3d_diou_loss

function Losses.box3d_heading_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_heading_cosine_loss"
  local _, _, target_heading = box3d_components(graph, target,
    name .. "/target")
  local _, _, prediction_heading = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_heading, target_heading,
    name .. "/difference", "float32")
  local desc = graph:new_operation("Cos", name .. "/cosine")
  desc:add_input(difference)
  desc:set_type("T", "float32")
  local heading_cosine = desc:finish()
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), heading_cosine, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.Box3DHeadingCosineLoss = Losses.box3d_heading_cosine_loss

function Losses.box3d_center_rmse_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_rmse_loss"
  local target_centers = box3d_components(graph, target, name .. "/target")
  local prediction_centers = box3d_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.Box3DCenterRMSELoss = Losses.box3d_center_rmse_loss

local function rotation_loss_matrices(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return target, prediction
end

function Losses.rotation_matrix_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_matrix_l1"
  local targets, predictions = rotation_loss_matrices(graph, target, prediction,
    name)
  local difference = tf.abs(graph, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Losses.RotationMatrixL1 = Losses.rotation_matrix_l1

function Losses.rotation_matrix_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_matrix_l2"
  local targets, predictions = rotation_loss_matrices(graph, target, prediction,
    name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.RotationMatrixL2 = Losses.rotation_matrix_l2

function Losses.rotation_orthogonality_loss(graph, rotation, options)
  options = options or {}
  local name = options.name or "rotation_orthogonality_loss"
  local matrix = tf.cast(graph, rotation, rotation.dtype or "float32",
    "float32", name .. "/rotation")
  local transposed = tf.transpose(graph, matrix, { 1, 0 },
    name .. "/transposed", "float32")
  local product = tf.matmul(graph, transposed, matrix, name .. "/product",
    "float32")
  local identity = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, name .. "/identity", "float32")
  local difference = tf.sub(graph, product, identity, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.RotationOrthogonalityLoss = Losses.rotation_orthogonality_loss

local function rotation_loss_determinant(graph, rotation, name)
  local matrix = tf.cast(graph, rotation, rotation.dtype or "float32",
    "float32", name .. "/rotation")
  local flat = tf.reshape(graph, matrix, { 9 }, name .. "/flat", "float32")
  local function entry(index, suffix)
    return tf.gather(graph, flat, tf.constant(graph, index,
      name .. "/index_" .. suffix, "int32"), 0, name .. "/entry_" .. suffix,
      "float32", "int32")
  end
  local a = entry(0, "a")
  local b = entry(1, "b")
  local c = entry(2, "c")
  local d = entry(3, "d")
  local e = entry(4, "e")
  local f = entry(5, "f")
  local g = entry(6, "g")
  local h = entry(7, "h")
  local i = entry(8, "i")
  local first = tf.mul(graph, a, tf.sub(graph, tf.mul(graph, e, i,
    name .. "/ei", "float32"), tf.mul(graph, f, h, name .. "/fh", "float32"),
    name .. "/ei_fh", "float32"), name .. "/first", "float32")
  local second = tf.mul(graph, b, tf.sub(graph, tf.mul(graph, d, i,
    name .. "/di", "float32"), tf.mul(graph, f, g, name .. "/fg", "float32"),
    name .. "/di_fg", "float32"), name .. "/second", "float32")
  local third = tf.mul(graph, c, tf.sub(graph, tf.mul(graph, d, h,
    name .. "/dh", "float32"), tf.mul(graph, e, g, name .. "/eg", "float32"),
    name .. "/dh_eg", "float32"), name .. "/third", "float32")
  return tf.add(graph, tf.sub(graph, first, second,
    name .. "/first_minus_second", "float32"), third,
    name .. "/determinant", "float32")
end

function Losses.rotation_determinant_loss(graph, rotation, options)
  options = options or {}
  local name = options.name or "rotation_determinant_loss"
  local determinant = rotation_loss_determinant(graph, rotation, name)
  local difference = tf.sub(graph, determinant, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/difference", "float32")
  return tf.square(graph, difference, name, "float32")
end

Losses.RotationDeterminantLoss = Losses.rotation_determinant_loss

function Losses.rotation_geodesic_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_geodesic_loss"
  local targets, predictions = rotation_loss_matrices(graph, target, prediction,
    name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0, 1 }, name .. "/dot", "float32",
    false)
  local geodesic_cosine = tf.div(graph, tf.sub(graph, dot, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/offset", "float32"),
    tf.constant(graph, 2, name .. "/two", "float32"), name .. "/cosine",
    "float32")
  geodesic_cosine = tf.maximum(graph, tf.minimum(graph, geodesic_cosine, tf.constant(graph, 1,
    name .. "/cosine_max", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  local desc = graph:new_operation("Acos", name .. "/angle")
  desc:add_input(geodesic_cosine)
  desc:set_type("T", "float32")
  return desc:finish()
end

Losses.RotationGeodesicLoss = Losses.rotation_geodesic_loss

local function quaternion_loss_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local dot = tf.reduce_sum(graph, tf.mul(graph, target, prediction,
    name .. "/dot_product", "float32"), { 1 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    prediction, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local cosines = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  cosines = tf.minimum(graph, tf.abs(graph, cosines, name .. "/absolute",
    "float32"), tf.constant(graph, 1, name .. "/one", "float32"),
    name .. "/clamped", "float32")
  return cosines, target_norm, prediction_norm,
    tf.sub(graph, prediction, target, name .. "/difference", "float32")
end

function Losses.quaternion_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_l1"
  local _, _, _, difference = quaternion_loss_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/l1_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Losses.QuaternionL1 = Losses.quaternion_l1

function Losses.quaternion_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_l2"
  local _, _, _, difference = quaternion_loss_values(graph, target, prediction,
    name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0, 1 }, name, "float32", false)
end

Losses.QuaternionL2 = Losses.quaternion_l2

function Losses.quaternion_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_cosine_loss"
  local cosines = quaternion_loss_values(graph, target, prediction, name)
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss",
    "float32"), cosines, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.QuaternionCosineLoss = Losses.quaternion_cosine_loss

function Losses.quaternion_angular_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_angular_loss"
  local cosines = quaternion_loss_values(graph, target, prediction, name)
  local desc = graph:new_operation("Acos", name .. "/angle")
  desc:add_input(cosines)
  desc:set_type("T", "float32")
  local angle = tf.mul(graph, desc:finish(), tf.constant(graph, 2,
    name .. "/two", "float32"), name .. "/angular", "float32")
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Losses.QuaternionAngularLoss = Losses.quaternion_angular_loss

function Losses.quaternion_norm_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_norm_loss"
  local _, target_norm, prediction_norm = quaternion_loss_values(graph, target,
    prediction, name)
  local target_error = tf.square(graph, tf.sub(graph, target_norm,
    tf.constant(graph, 1, name .. "/one_target", "float32"),
    name .. "/target_difference", "float32"),
    name .. "/target_error_squared", "float32")
  local prediction_error = tf.square(graph, tf.sub(graph, prediction_norm,
    tf.constant(graph, 1, name .. "/one_prediction", "float32"),
    name .. "/prediction_difference", "float32"),
    name .. "/prediction_error_squared", "float32")
  local total = tf.reduce_mean(graph, tf.add(graph, target_error,
    prediction_error, name .. "/sum", "float32"), { 0 }, name .. "/total",
    "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.QuaternionNormLoss = Losses.quaternion_norm_loss

local function signal_loss_values(graph, target, prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, target,
    target.dtype or "float32", "float32", name .. "/target_int"),
    name .. "/target", "float32"), "float32", "float32",
    name .. "/target_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    prediction, prediction.dtype or "float32", "float32",
    name .. "/prediction_int"), name .. "/prediction", "float32"), "float32",
    "float32", name .. "/prediction_flat")
  return targets, predictions, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
end

function Losses.signal_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "signal_l1"
  local _, _, difference = signal_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Losses.SignalL1 = Losses.signal_l1

function Losses.signal_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "signal_l2"
  local _, _, difference = signal_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Losses.SignalL2 = Losses.signal_l2

function Losses.signal_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "signal_rmse"
  local _, _, difference = signal_loss_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.SignalRMSE = Losses.signal_rmse

function Losses.signal_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "signal_cosine_loss"
  local targets, predictions = signal_loss_values(graph, target, prediction,
    name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    predictions, name .. "/prediction_squared", "float32"), { 0 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local signal_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  signal_cosine = tf.maximum(graph, tf.minimum(graph, signal_cosine, tf.constant(graph, 1,
    name .. "/one_cosine", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    signal_cosine, name, "float32")
end

Losses.SignalCosineLoss = Losses.signal_cosine_loss

function Losses.signal_snr_loss(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_snr_loss"
  local targets, _, difference = signal_loss_values(graph, clean, noisy, name)
  local clean_energy = tf.maximum(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/clean_squared", "float32"), { 0 },
    name .. "/clean_energy_raw", "float32", false), tf.constant(graph, 1e-12,
    name .. "/clean_epsilon", "float32"), name .. "/clean_energy", "float32")
  local noise_energy = tf.maximum(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/noise_squared", "float32"), { 0 },
    name .. "/noise_energy_raw", "float32", false), tf.constant(graph, 1e-12,
    name .. "/noise_epsilon", "float32"), name .. "/noise_energy", "float32")
  local ratio = tf.div(graph, noise_energy, clean_energy, name .. "/ratio",
    "float32")
  local logarithm = tf.div(graph, tf.log(graph, ratio, name .. "/log",
    "float32"), tf.constant(graph, math.log(10), name .. "/log_ten",
    "float32"), name .. "/log10", "float32")
  return tf.mul(graph, logarithm, tf.constant(graph, 10, name .. "/ten",
    "float32"), name, "float32")
end

Losses.SignalSNRLoss = Losses.signal_snr_loss

local function signal_regularization_values(graph, signal, name)
  return tf.cast(graph, Ops.flatten(graph, tf.cast(graph, signal,
    signal.dtype or "float32", "float32", name .. "/signal_int"),
    name .. "/signal", "float32"), "float32", "float32",
    name .. "/signal_flat")
end

function Losses.signal_gradient_loss(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_gradient_loss"
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local values = signal_regularization_values(graph, signal, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous = tf.gather(graph, values, tf.constant(graph,
    previous_indices, name .. "/previous_indices", "int32"), 0,
    name .. "/previous", "float32", "int32")
  local following = tf.gather(graph, values, tf.constant(graph,
    next_indices, name .. "/next_indices", "int32"), 0, name .. "/following",
    "float32", "int32")
  local difference = tf.sub(graph, following, previous, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.SignalGradientLoss = Losses.signal_gradient_loss

function Losses.signal_smoothness_loss(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_smoothness_loss"
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local values = signal_regularization_values(graph, signal, name)
  local previous_indices, center_indices, next_indices = {}, {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    center_indices[#center_indices + 1] = index + 1
    next_indices[#next_indices + 1] = index + 2
  end
  local previous = tf.gather(graph, values, tf.constant(graph,
    previous_indices, name .. "/previous_indices", "int32"), 0,
    name .. "/previous", "float32", "int32")
  local center = tf.gather(graph, values, tf.constant(graph, center_indices,
    name .. "/center_indices", "int32"), 0, name .. "/center", "float32",
    "int32")
  local following = tf.gather(graph, values, tf.constant(graph, next_indices,
    name .. "/next_indices", "int32"), 0, name .. "/following", "float32",
    "int32")
  local second = tf.add(graph, tf.sub(graph, following, tf.mul(graph,
    tf.constant(graph, 2, name .. "/two", "float32"), center,
    name .. "/center_scaled", "float32"), name .. "/linear_difference",
    "float32"), previous, name .. "/second_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, second,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.SignalSmoothnessLoss = Losses.signal_smoothness_loss

function Losses.signal_energy_loss(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_energy_loss"
  local values = signal_regularization_values(graph, signal, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.SignalEnergyLoss = Losses.signal_energy_loss

function Losses.signal_peak_loss(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_peak_loss"
  local values = signal_regularization_values(graph, signal, name)
  local peak = tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/absolute", "float32"), { 0 }, name .. "/peak", "float32", false)
  return tf.square(graph, peak, name, "float32")
end

Losses.SignalPeakLoss = Losses.signal_peak_loss

function Losses.signal_dynamic_range_loss(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_dynamic_range_loss"
  local values = signal_regularization_values(graph, signal, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  local range = tf.sub(graph, maximum, minimum, name .. "/range", "float32")
  return tf.square(graph, range, name, "float32")
end

Losses.SignalDynamicRangeLoss = Losses.signal_dynamic_range_loss

local function histogram_loss_probabilities(graph, counts, name)
  local values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, counts,
    counts.dtype or "float32", "float32", name .. "/counts_int"),
    name .. "/counts", "float32"), "float32", "float32",
    name .. "/counts_flat")
  local total = tf.maximum(graph, tf.reduce_sum(graph, values, { 0 },
    name .. "/total_raw", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/total", "float32")
  return tf.div(graph, values, total, name .. "/probabilities", "float32")
end

local function histogram_loss_safe(graph, probabilities, name)
  return tf.maximum(graph, probabilities, tf.constant(graph, 1e-12,
    name .. "/safe_epsilon", "float32"), name .. "/safe", "float32")
end

function Losses.histogram_l1_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_l1_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_sum(graph, difference, { 0 }, name, "float32", false)
end

Losses.HistogramL1Loss = Losses.histogram_l1_loss

function Losses.histogram_l2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_l2_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local difference = tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32")
  return tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.HistogramL2Loss = Losses.histogram_l2_loss

function Losses.histogram_cross_entropy_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_cross_entropy_loss"
  local target_probabilities = histogram_loss_safe(graph,
    histogram_loss_probabilities(graph, target, name .. "/target"),
    name .. "/target")
  local prediction_probabilities = histogram_loss_safe(graph,
    histogram_loss_probabilities(graph, prediction, name .. "/prediction"),
    name .. "/prediction")
  local products = tf.mul(graph, target_probabilities, tf.log(graph,
    prediction_probabilities, name .. "/log", "float32"), name .. "/products",
    "float32")
  return tf.mul(graph, tf.reduce_sum(graph, products, { 0 },
    name .. "/sum", "float32", false), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name, "float32")
end

Losses.HistogramCrossEntropyLoss = Losses.histogram_cross_entropy_loss

local function histogram_loss_kl(graph, first, second, name)
  local first_safe = histogram_loss_safe(graph, first, name .. "/first")
  local second_safe = histogram_loss_safe(graph, second, name .. "/second")
  local log_ratio = tf.sub(graph, tf.log(graph, first_safe,
    name .. "/log_first", "float32"), tf.log(graph, second_safe,
    name .. "/log_second", "float32"), name .. "/log_ratio", "float32")
  return tf.reduce_sum(graph, tf.mul(graph, first_safe, log_ratio,
    name .. "/products", "float32"), { 0 }, name .. "/sum", "float32", false)
end

function Losses.histogram_kl_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_kl_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  return histogram_loss_kl(graph, target_probabilities,
    prediction_probabilities, name)
end

Losses.HistogramKLLoss = Losses.histogram_kl_loss

function Losses.histogram_jensen_shannon_loss(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_jensen_shannon_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local midpoint = tf.mul(graph, tf.add(graph, target_probabilities,
    prediction_probabilities, name .. "/probability_sum", "float32"),
    tf.constant(graph, 0.5, name .. "/half", "float32"), name .. "/midpoint",
    "float32")
  local first = histogram_loss_kl(graph, target_probabilities, midpoint,
    name .. "/first")
  local second = histogram_loss_kl(graph, prediction_probabilities, midpoint,
    name .. "/second")
  return tf.mul(graph, tf.add(graph, first, second, name .. "/sum",
    "float32"), tf.constant(graph, 0.5, name .. "/half_result", "float32"),
    name, "float32")
end

Losses.HistogramJensenShannonLoss = Losses.histogram_jensen_shannon_loss

function Losses.histogram_chi_square_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_chi_square_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local difference = tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32")
  local denominator = tf.maximum(graph, tf.add(graph, target_probabilities,
    prediction_probabilities, name .. "/denominator_raw", "float32"),
    tf.constant(graph, 1e-12, name .. "/epsilon", "float32"),
    name .. "/denominator", "float32")
  local values = tf.div(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), denominator, name .. "/values", "float32")
  return tf.reduce_sum(graph, values, { 0 }, name, "float32", false)
end

Losses.HistogramChiSquareLoss = Losses.histogram_chi_square_loss

function Losses.histogram_bhattacharyya_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_bhattacharyya_loss"
  local target_probabilities = histogram_loss_safe(graph,
    histogram_loss_probabilities(graph, target, name .. "/target"),
    name .. "/target")
  local prediction_probabilities = histogram_loss_safe(graph,
    histogram_loss_probabilities(graph, prediction, name .. "/prediction"),
    name .. "/prediction")
  local coefficient = tf.reduce_sum(graph, tf.sqrt(graph, tf.mul(graph,
    target_probabilities, prediction_probabilities, name .. "/product",
    "float32"), name .. "/root", "float32"), { 0 }, name .. "/coefficient",
    "float32", false)
  coefficient = tf.maximum(graph, coefficient, tf.constant(graph, 1e-12,
    name .. "/coefficient_epsilon", "float32"), name .. "/safe_coefficient",
    "float32")
  return tf.mul(graph, tf.log(graph, coefficient, name .. "/log", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"), name, "float32")
end

Losses.HistogramBhattacharyyaLoss = Losses.histogram_bhattacharyya_loss

function Losses.histogram_hellinger_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_hellinger_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local difference = tf.sub(graph, tf.sqrt(graph, target_probabilities,
    name .. "/target_root", "float32"), tf.sqrt(graph,
    prediction_probabilities, name .. "/prediction_root", "float32"),
    name .. "/difference", "float32")
  local squared_sum = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_sum", "float32",
    false)
  return tf.sqrt(graph, tf.mul(graph, squared_sum, tf.constant(graph, 0.5,
    name .. "/half", "float32"), name .. "/scaled", "float32"), name,
    "float32")
end

Losses.HistogramHellingerLoss = Losses.histogram_hellinger_loss

function Losses.histogram_total_variation_loss(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_total_variation_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local absolute = tf.abs(graph, tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32"),
    name .. "/absolute", "float32")
  local total = tf.reduce_sum(graph, absolute, { 0 }, name .. "/sum",
    "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Losses.HistogramTotalVariationLoss = Losses.histogram_total_variation_loss

function Losses.histogram_overlap_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_overlap_loss"
  local target_probabilities = histogram_loss_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_loss_probabilities(graph,
    prediction, name .. "/prediction")
  local minimum = tf.minimum(graph, target_probabilities,
    prediction_probabilities, name .. "/minimum", "float32")
  local overlap = tf.reduce_sum(graph, minimum, { 0 }, name .. "/overlap",
    "float32", false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    overlap, name, "float32")
end

Losses.HistogramOverlapLoss = Losses.histogram_overlap_loss

local function point_loss_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, prediction, target, name .. "/difference",
    "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 1 },
    name .. "/difference_sum", "float32", false), name .. "/distances",
    "float32")
  return difference, distances
end

function Losses.point_l1(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_l1"
  local difference = point_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Losses.PointL1 = Losses.point_l1

function Losses.point_l2(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_l2"
  local difference = point_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0, 1 }, name, "float32", false)
end

Losses.PointL2 = Losses.point_l2

function Losses.point_distance_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_distance_loss"
  local _, distances = point_loss_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Losses.PointDistanceLoss = Losses.point_distance_loss

function Losses.point_rmse_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_rmse_loss"
  local difference = point_loss_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/error_squared", "float32"), { 0, 1 }, name .. "/mean",
    "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.PointRMSELoss = Losses.point_rmse_loss

function Losses.point_margin_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_margin_loss"
  local margin = options.margin or 1
  local _, distances = point_loss_values(graph, target, prediction, name)
  local values = tf.maximum(graph, tf.sub(graph, distances,
    tf.constant(graph, margin, name .. "/margin", "float32"),
    name .. "/margin_difference", "float32"), tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Losses.PointMarginLoss = Losses.point_margin_loss

local function embedding_loss_cosine(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local dot = tf.reduce_sum(graph, tf.mul(graph, target, prediction,
    name .. "/dot_product", "float32"), { 1 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    prediction, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local cosines = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  cosines = tf.maximum(graph, tf.minimum(graph, cosines, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return cosines, target, prediction
end

function Losses.embedding_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_cosine_loss"
  local cosines = embedding_loss_cosine(graph, target, prediction, name)
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss",
    "float32"), cosines, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.EmbeddingCosineLoss = Losses.embedding_cosine_loss

function Losses.embedding_l2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_l2_loss"
  local _, targets, predictions = embedding_loss_cosine(graph, target,
    prediction, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingL2Loss = Losses.embedding_l2_loss

function Losses.embedding_centroid_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_loss"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local difference = tf.sub(graph, values, centroid, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingCentroidLoss = Losses.embedding_centroid_loss

function Losses.embedding_pairwise_cosine_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_loss"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local norms = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 1 }, name .. "/squared_sum", "float32",
    false), name .. "/norms", "float32")
  norms = tf.maximum(graph, norms, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_norms", "float32")
  local expanded_norms = tf.expand_dims(graph, norms, 1,
    name .. "/norms_expanded", "float32")
  local normalized = tf.div(graph, values, expanded_norms,
    name .. "/normalized", "float32")
  local transposed = tf.transpose(graph, normalized, { 1, 0 },
    name .. "/transposed", "float32")
  local gram = tf.matmul(graph, normalized, transposed, name .. "/gram",
    "float32")
  local cosines = tf.maximum(graph, tf.minimum(graph, gram, tf.constant(graph,
    1, name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  local losses = tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss",
    "float32"), cosines, name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingPairwiseCosineLoss = Losses.embedding_pairwise_cosine_loss

function Losses.embedding_cosine_margin_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_cosine_margin_loss"
  local margin = options.margin or 0.5
  local cosines = embedding_loss_cosine(graph, target, prediction, name)
  local losses = tf.maximum(graph, tf.sub(graph, cosines, tf.constant(graph,
    margin, name .. "/margin", "float32"), name .. "/difference", "float32"),
    tf.constant(graph, 0, name .. "/zero", "float32"), name .. "/losses",
    "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.EmbeddingCosineMarginLoss = Losses.embedding_cosine_margin_loss

local function embedding_loss_pairwise_gram(graph, embeddings, name)
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local norms = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 1 }, name .. "/squared_sum", "float32",
    false), name .. "/norms", "float32")
  norms = tf.maximum(graph, norms, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_norms", "float32")
  local expanded_norms = tf.expand_dims(graph, norms, 1,
    name .. "/norms_expanded", "float32")
  local normalized = tf.div(graph, values, expanded_norms,
    name .. "/normalized", "float32")
  local transposed = tf.transpose(graph, normalized, { 1, 0 },
    name .. "/transposed", "float32")
  local gram = tf.matmul(graph, normalized, transposed, name .. "/gram",
    "float32")
  return tf.maximum(graph, tf.minimum(graph, gram, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

function Losses.embedding_pairwise_cosine_std_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_std_loss"
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, gram, { 0, 1 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, gram, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/std_squared", "float32"), { 0, 1 }, name .. "/variance",
    "float32", false)
  return tf.sqrt(graph, variance, name, "float32")
end

Losses.EmbeddingPairwiseCosineStdLoss =
  Losses.embedding_pairwise_cosine_std_loss

function Losses.embedding_pairwise_cosine_max_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_max_loss"
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  return tf.reduce_max(graph, gram, { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingPairwiseCosineMaxLoss =
  Losses.embedding_pairwise_cosine_max_loss

function Losses.embedding_centroid_norm_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_norm_loss"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local squared = tf.reduce_sum(graph, tf.square(graph, centroid,
    name .. "/centroid_squared", "float32"), { 0 }, name .. "/centroid_sum",
    "float32", false)
  return tf.square(graph, tf.sqrt(graph, squared, name .. "/centroid_norm",
    "float32"), name, "float32")
end

Losses.EmbeddingCentroidNormLoss = Losses.embedding_centroid_norm_loss

function Losses.embedding_centroid_distance_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_distance_loss"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local difference = tf.sub(graph, values, centroid, name .. "/difference",
    "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 1 },
    name .. "/difference_sum", "float32", false), name .. "/distances",
    "float32")
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Losses.EmbeddingCentroidDistanceLoss =
  Losses.embedding_centroid_distance_loss

function Losses.embedding_variance_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_variance_loss"
  local target_variance = options.target_variance or 1
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/difference",
    "float32")
  local per_dimension = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/per_dimension",
    "float32", false)
  local variance = tf.reduce_mean(graph, per_dimension, { 0 },
    name .. "/variance", "float32", false)
  local gap = tf.sub(graph, variance, tf.constant(graph, target_variance,
    name .. "/target_variance", "float32"), name .. "/gap", "float32")
  return tf.square(graph, gap, name, "float32")
end

Losses.EmbeddingVarianceLoss = Losses.embedding_variance_loss

function Losses.embedding_pairwise_cosine_variance_loss(graph, embeddings,
    options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_variance_loss"
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, gram, { 0, 1 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, gram, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingPairwiseCosineVarianceLoss =
  Losses.embedding_pairwise_cosine_variance_loss

local function embedding_centroid_loss_cosines(graph, embeddings, name)
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local norms = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 1 }, name .. "/squared_sum", "float32",
    false), name .. "/norms", "float32")
  norms = tf.maximum(graph, norms, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_norms", "float32")
  local expanded_norms = tf.expand_dims(graph, norms, 1,
    name .. "/norms_expanded", "float32")
  local normalized = tf.div(graph, values, expanded_norms,
    name .. "/normalized", "float32")
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local centroid_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    centroid, name .. "/centroid_squared", "float32"), { 0 },
    name .. "/centroid_sum", "float32", false), name .. "/centroid_norm",
    "float32")
  centroid_norm = tf.maximum(graph, centroid_norm, tf.constant(graph, 1e-12,
    name .. "/centroid_epsilon", "float32"), name .. "/safe_centroid_norm",
    "float32")
  local normalized_centroid = tf.div(graph, centroid, centroid_norm,
    name .. "/normalized_centroid", "float32")
  local cosines = tf.reduce_sum(graph, tf.mul(graph, normalized,
    normalized_centroid, name .. "/product", "float32"), { 1 },
    name .. "/cosine", "float32", false)
  return tf.maximum(graph, tf.minimum(graph, cosines, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

function Losses.embedding_centroid_cosine_mean_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_mean_loss"
  local cosines = embedding_centroid_loss_cosines(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, cosines, { 0 }, name .. "/mean",
    "float32", false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    mean, name, "float32")
end

Losses.EmbeddingCentroidCosineMeanLoss =
  Losses.embedding_centroid_cosine_mean_loss

function Losses.embedding_centroid_cosine_min_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_min_loss"
  local cosines = embedding_centroid_loss_cosines(graph, embeddings, name)
  local minimum = tf.reduce_min(graph, cosines, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    minimum, name, "float32")
end

Losses.EmbeddingCentroidCosineMinLoss =
  Losses.embedding_centroid_cosine_min_loss

function Losses.embedding_centroid_cosine_max_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_max_loss"
  local cosines = embedding_centroid_loss_cosines(graph, embeddings, name)
  local maximum = tf.reduce_max(graph, cosines, { 0 }, name .. "/maximum",
    "float32", false)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    maximum, name, "float32")
end

Losses.EmbeddingCentroidCosineMaxLoss =
  Losses.embedding_centroid_cosine_max_loss

function Losses.embedding_centroid_cosine_std_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_std_loss"
  local cosines = embedding_centroid_loss_cosines(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, cosines, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, cosines, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/std_squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Losses.EmbeddingCentroidCosineStdLoss =
  Losses.embedding_centroid_cosine_std_loss

local function embedding_loss_identity(graph, size, name)
  local values = {}
  for row = 1, size do
    values[row] = {}
    for column = 1, size do values[row][column] = row == column and 1 or 0 end
  end
  return tf.constant(graph, values, name, "float32")
end

function Losses.embedding_alignment_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_alignment_loss"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingAlignmentLoss = Losses.embedding_alignment_loss

function Losses.embedding_uniformity_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_uniformity_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local column = tf.expand_dims(graph, values, 1, name .. "/column",
    "float32")
  local row = tf.expand_dims(graph, values, 0, name .. "/row", "float32")
  local difference = tf.sub(graph, column, row, name .. "/difference",
    "float32")
  local squared = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 2 }, name .. "/squared_sum", "float32",
    false)
  local kernel = tf.exp(graph, tf.mul(graph, squared, tf.constant(graph, -2,
    name .. "/minus_two", "float32"), name .. "/scaled", "float32"),
    name .. "/kernel", "float32")
  local identity = embedding_loss_identity(graph, size,
    name .. "/binary_identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/binary_one",
    "float32"), identity, name .. "/mask", "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, kernel, mask,
    name .. "/masked_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/binary_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Losses.EmbeddingUniformityLoss = Losses.embedding_uniformity_loss

local function embedding_loss_label_masks(graph, labels, size, name)
  local values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/labels_flat")
  local column = tf.expand_dims(graph, values, 1, name .. "/labels_column",
    "int32")
  local row = tf.expand_dims(graph, values, 0, name .. "/labels_row", "int32")
  local same = tf.cast(graph, tf.equal(graph, column, row,
    name .. "/same_labels", "int32"), "bool", "float32",
    name .. "/same_float")
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local off_diagonal = tf.sub(graph, tf.constant(graph, 1,
    name .. "/offdiagonal_one", "float32"), identity,
    name .. "/off_diagonal", "float32")
  local positive = tf.mul(graph, same, off_diagonal, name .. "/positive_mask",
    "float32")
  local negative = tf.sub(graph, tf.constant(graph, 1, name .. "/negative_one",
    "float32"), same, name .. "/negative_mask", "float32")
  return positive, negative
end

local function embedding_loss_label_similarity(graph, embeddings, labels,
    positive, options, name)
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive_mask, negative_mask = embedding_loss_label_masks(graph, labels,
    size, name)
  local mask = positive and positive_mask or negative_mask
  local total = tf.reduce_sum(graph, tf.mul(graph, gram, mask,
    name .. "/masked_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/label_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name .. "/similarity", "float32")
end

function Losses.embedding_positive_similarity_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_positive_similarity_loss"
  local similarity = embedding_loss_label_similarity(graph, embeddings, labels,
    true, options, name)
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    similarity, name, "float32")
end

Losses.EmbeddingPositiveSimilarityLoss =
  Losses.embedding_positive_similarity_loss

function Losses.embedding_negative_similarity_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_negative_similarity_loss"
  return embedding_loss_label_similarity(graph, embeddings, labels, false,
    options, name)
end

Losses.EmbeddingNegativeSimilarityLoss =
  Losses.embedding_negative_similarity_loss

function Losses.embedding_similarity_gap_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_similarity_gap_loss"
  local margin = options.margin or 1
  local positive = embedding_loss_label_similarity(graph, embeddings, labels,
    true, options, name .. "/positive")
  local negative = embedding_loss_label_similarity(graph, embeddings, labels,
    false, options, name .. "/negative")
  local gap = tf.sub(graph, positive, negative, name .. "/gap", "float32")
  local losses = tf.maximum(graph, tf.sub(graph, tf.constant(graph, margin,
    name .. "/margin", "float32"), gap, name .. "/difference", "float32"),
    tf.constant(graph, 0, name .. "/zero", "float32"), name, "float32")
  return losses
end

Losses.EmbeddingSimilarityGapLoss = Losses.embedding_similarity_gap_loss

function Losses.embedding_retrieval_infonce_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_infonce_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local temperature = options.temperature or 1
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive = embedding_loss_label_masks(graph, labels, size, name)
  local identity = embedding_loss_identity(graph, size,
    name .. "/infonce_identity")
  local off_diagonal = tf.sub(graph, tf.constant(graph, 1,
    name .. "/infonce_one", "float32"), identity,
    name .. "/infonce_off_diagonal", "float32")
  local scaled = tf.div(graph, gram, tf.constant(graph, temperature,
    name .. "/temperature", "float32"), name .. "/scaled", "float32")
  local exponentials = tf.exp(graph, scaled, name .. "/exponentials",
    "float32")
  local positive_sum = tf.reduce_sum(graph, tf.mul(graph, exponentials,
    positive, name .. "/positive_product", "float32"), { 1 },
    name .. "/positive_sum", "float32", false)
  local all_sum = tf.reduce_sum(graph, tf.mul(graph, exponentials,
    off_diagonal, name .. "/all_product", "float32"), { 1 },
    name .. "/all_sum", "float32", false)
  local ratio = tf.div(graph, tf.maximum(graph, positive_sum,
    tf.constant(graph, 1e-12, name .. "/positive_epsilon", "float32"),
    name .. "/safe_positive", "float32"), tf.maximum(graph, all_sum,
    tf.constant(graph, 1e-12, name .. "/all_epsilon", "float32"),
    name .. "/safe_all", "float32"), name .. "/ratio", "float32")
  local losses = tf.mul(graph, tf.log(graph, tf.minimum(graph, ratio,
    tf.constant(graph, 1, name .. "/one_ratio", "float32"),
    name .. "/ratio_min", "float32"), name .. "/log", "float32"),
    tf.constant(graph, -1, name .. "/infonce_minus_one", "float32"),
    name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.EmbeddingRetrievalInfoNCELoss =
  Losses.embedding_retrieval_infonce_loss

local function embedding_retrieval_extremes(graph, gram, positive, negative,
    name)
  local positive_bool = tf.greater(graph, positive, tf.constant(graph, 0,
    name .. "/positive_zero", "float32"), name .. "/positive_bool", "float32")
  local negative_bool = tf.greater(graph, negative, tf.constant(graph, 0,
    name .. "/negative_zero", "float32"), name .. "/negative_bool", "float32")
  local masked_positive = tf.where(graph, positive_bool, gram, tf.constant(
    graph, 1e9, name .. "/large_positive", "float32"),
    name .. "/masked_positive", "float32")
  local masked_negative = tf.where(graph, negative_bool, gram, tf.constant(
    graph, -1e9, name .. "/large_negative", "float32"),
    name .. "/masked_negative", "float32")
  local minimum_positive = tf.reduce_min(graph, masked_positive, { 1 },
    name .. "/minimum_positive", "float32", false)
  local maximum_negative = tf.reduce_max(graph, masked_negative, { 1 },
    name .. "/maximum_negative", "float32", false)
  local positive_sum = tf.reduce_sum(graph, tf.mul(graph, gram, positive,
    name .. "/positive_product", "float32"), { 1 }, name .. "/positive_sum",
    "float32", false)
  local positive_count = tf.reduce_sum(graph, positive, { 1 },
    name .. "/positive_count", "float32", false)
  positive_count = tf.maximum(graph, positive_count, tf.constant(graph, 1e-12,
    name .. "/count_epsilon", "float32"), name .. "/safe_count", "float32")
  local mean_positive = tf.div(graph, positive_sum, positive_count,
    name .. "/mean_positive", "float32")
  return minimum_positive, maximum_negative, mean_positive
end

function Losses.embedding_retrieval_margin_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_margin_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local margin = options.margin or 0.2
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive, negative = embedding_loss_label_masks(graph, labels, size,
    name)
  local minimum_positive, maximum_negative = embedding_retrieval_extremes(
    graph, gram, positive, negative, name)
  local losses = tf.maximum(graph, tf.add(graph, tf.constant(graph, margin,
    name .. "/margin", "float32"), tf.sub(graph, maximum_negative,
    minimum_positive, name .. "/difference", "float32"), name .. "/margin_sum",
    "float32"), tf.constant(graph, 0, name .. "/zero", "float32"),
    name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.EmbeddingRetrievalMarginLoss =
  Losses.embedding_retrieval_margin_loss

function Losses.embedding_retrieval_triplet_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_triplet_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local margin = options.margin or 0.2
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive, negative = embedding_loss_label_masks(graph, labels, size,
    name)
  local _, maximum_negative, mean_positive = embedding_retrieval_extremes(
    graph, gram, positive, negative, name)
  local losses = tf.maximum(graph, tf.add(graph, tf.constant(graph, margin,
    name .. "/margin", "float32"), tf.sub(graph, maximum_negative,
    mean_positive, name .. "/difference", "float32"), name .. "/margin_sum",
    "float32"), tf.constant(graph, 0, name .. "/zero", "float32"),
    name .. "/losses", "float32")
  return tf.reduce_mean(graph, losses, { 0 }, name, "float32", false)
end

Losses.EmbeddingRetrievalTripletLoss =
  Losses.embedding_retrieval_triplet_loss

function Losses.embedding_retrieval_binary_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_binary_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive = embedding_loss_label_masks(graph, labels, size, name)
  local identity = embedding_loss_identity(graph, size,
    name .. "/binary_identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/binary_one",
    "float32"), identity, name .. "/mask", "float32")
  local difference = tf.sub(graph, gram, positive, name .. "/difference",
    "float32")
  local squared = tf.mul(graph, tf.square(graph, difference,
    name .. "/binary_squared", "float32"), mask, name .. "/masked_squared",
    "float32")
  local total = tf.reduce_sum(graph, squared, { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/binary_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Losses.EmbeddingRetrievalBinaryLoss =
  Losses.embedding_retrieval_binary_loss

function Losses.embedding_retrieval_separation_loss(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_separation_loss"
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local gram = embedding_loss_pairwise_gram(graph, embeddings, name)
  local positive, negative = embedding_loss_label_masks(graph, labels, size,
    name)
  local positive_sum = tf.reduce_sum(graph, tf.mul(graph, gram, positive,
    name .. "/positive_product", "float32"), { 0, 1 }, name .. "/positive_sum",
    "float32", false)
  local positive_count = tf.maximum(graph, tf.reduce_sum(graph, positive,
    { 0, 1 }, name .. "/positive_count_raw", "float32", false),
    tf.constant(graph, 1e-12, name .. "/positive_epsilon", "float32"),
    name .. "/safe_positive_count", "float32")
  local negative_sum = tf.reduce_sum(graph, tf.mul(graph, gram, negative,
    name .. "/negative_product", "float32"), { 0, 1 }, name .. "/negative_sum",
    "float32", false)
  local negative_count = tf.maximum(graph, tf.reduce_sum(graph, negative,
    { 0, 1 }, name .. "/negative_count_raw", "float32", false),
    tf.constant(graph, 1e-12, name .. "/negative_epsilon", "float32"),
    name .. "/safe_negative_count", "float32")
  local positive_mean = tf.div(graph, positive_sum, positive_count,
    name .. "/positive_mean", "float32")
  local negative_mean = tf.div(graph, negative_sum, negative_count,
    name .. "/negative_mean", "float32")
  return tf.add(graph, tf.constant(graph, 1, name .. "/separation_one",
    "float32"), tf.sub(graph, negative_mean, positive_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.EmbeddingRetrievalSeparationLoss =
  Losses.embedding_retrieval_separation_loss

local function embedding_loss_pairwise_distances(graph, embeddings, options,
    name)
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local column = tf.expand_dims(graph, values, 1, name .. "/column",
    "float32")
  local row = tf.expand_dims(graph, values, 0, name .. "/row", "float32")
  local difference = tf.sub(graph, column, row, name .. "/difference",
    "float32")
  local squared = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 2 }, name .. "/squared_sum", "float32",
    false)
  local distances = tf.sqrt(graph, squared, name .. "/distances", "float32")
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  return distances, mask
end

local function embedding_distance_mean_value(graph, distances, mask, name)
  local total = tf.reduce_sum(graph, tf.mul(graph, distances, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/total", "float32",
    false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/count_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name .. "/mean_value", "float32")
end

function Losses.embedding_pairwise_distance_mean_loss(graph, embeddings,
    options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_mean_loss"
  local distances, mask = embedding_loss_pairwise_distances(graph, embeddings,
    options, name)
  return embedding_distance_mean_value(graph, distances, mask, name)
end

Losses.EmbeddingPairwiseDistanceMeanLoss =
  Losses.embedding_pairwise_distance_mean_loss

function Losses.embedding_pairwise_distance_variance_loss(graph, embeddings,
    options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_variance_loss"
  local distances, mask = embedding_loss_pairwise_distances(graph, embeddings,
    options, name)
  local mean = embedding_distance_mean_value(graph, distances, mask,
    name .. "/mean")
  local difference = tf.sub(graph, distances, mean,
    name .. "/variance_difference", "float32")
  local squared = tf.mul(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), mask, name .. "/masked",
    "float32")
  local total = tf.reduce_sum(graph, squared, { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/variance_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Losses.EmbeddingPairwiseDistanceVarianceLoss =
  Losses.embedding_pairwise_distance_variance_loss

function Losses.embedding_pairwise_distance_std_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_std_loss"
  local variance = Losses.embedding_pairwise_distance_variance_loss(graph,
    embeddings, { num_embeddings = options.num_embeddings,
      name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Losses.EmbeddingPairwiseDistanceStdLoss =
  Losses.embedding_pairwise_distance_std_loss

function Losses.embedding_pairwise_distance_max_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_max_loss"
  local distances, mask = embedding_loss_pairwise_distances(graph, embeddings,
    options, name)
  local masked = tf.where(graph, tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32"), distances,
    tf.constant(graph, -1e9, name .. "/large_negative", "float32"),
    name .. "/masked", "float32")
  return tf.reduce_max(graph, masked, { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingPairwiseDistanceMaxLoss =
  Losses.embedding_pairwise_distance_max_loss

function Losses.embedding_pairwise_distance_min_loss(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_min_loss"
  local distances, mask = embedding_loss_pairwise_distances(graph, embeddings,
    options, name)
  local masked = tf.where(graph, tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32"), distances,
    tf.constant(graph, 1e9, name .. "/large_positive", "float32"),
    name .. "/masked", "float32")
  return tf.reduce_min(graph, masked, { 0, 1 }, name, "float32", false)
end

Losses.EmbeddingPairwiseDistanceMinLoss =
  Losses.embedding_pairwise_distance_min_loss

local function curve_loss_values(graph, y_true, y_prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y_true,
    y_true.dtype or "float32", "float32", name .. "/y_true_int"),
    name .. "/y_true", "float32"), "float32", "float32",
    name .. "/y_true_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    y_prediction, y_prediction.dtype or "float32", "float32",
    name .. "/y_prediction_int"), name .. "/y_prediction", "float32"),
    "float32", "float32", name .. "/y_prediction_flat")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return difference
end

function Losses.curve_l1_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_l1_loss"
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Losses.CurveL1Loss = Losses.curve_l1_loss

function Losses.curve_l2_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_l2_loss"
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Losses.CurveL2Loss = Losses.curve_l2_loss

function Losses.curve_rmse_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_rmse_loss"
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.CurveRMSELoss = Losses.curve_rmse_loss

function Losses.curve_max_error(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_max_error"
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Losses.CurveMaxError = Losses.curve_max_error

function Losses.curve_area_error(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_area_error"
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y_true,
    y_true.dtype or "float32", "float32", name .. "/y_true_int"),
    name .. "/y_true", "float32"), "float32", "float32",
    name .. "/y_true_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    y_prediction, y_prediction.dtype or "float32", "float32",
    name .. "/y_prediction_int"), name .. "/y_prediction", "float32"),
    "float32", "float32", name .. "/y_prediction_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0, name .. "/x_next",
    "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous, name .. "/x_difference",
    "float32")
  local true_previous = tf.gather(graph, targets, previous_index, 0,
    name .. "/true_previous", "float32", "int32")
  local true_next = tf.gather(graph, targets, next_index, 0, name .. "/true_next",
    "float32", "int32")
  local prediction_previous = tf.gather(graph, predictions, previous_index, 0,
    name .. "/prediction_previous", "float32", "int32")
  local prediction_next = tf.gather(graph, predictions, next_index, 0,
    name .. "/prediction_next", "float32", "int32")
  local true_areas = tf.mul(graph, x_difference, tf.mul(graph, tf.constant(
    graph, 0.5, name .. "/true_half", "float32"), tf.add(graph, true_previous,
    true_next, name .. "/true_sum", "float32"), name .. "/true_heights",
    "float32"), name .. "/true_areas", "float32")
  local prediction_areas = tf.mul(graph, x_difference, tf.mul(graph,
    tf.constant(graph, 0.5, name .. "/prediction_half", "float32"),
    tf.add(graph, prediction_previous, prediction_next,
    name .. "/prediction_sum", "float32"), name .. "/prediction_heights",
    "float32"), name .. "/prediction_areas", "float32")
  local true_area = tf.reduce_sum(graph, true_areas, { 0 }, name .. "/true_area",
    "float32", false)
  local prediction_area = tf.reduce_sum(graph, prediction_areas, { 0 },
    name .. "/prediction_area", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_area, true_area,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAreaError = Losses.curve_area_error

local function curve_slope_loss_values(graph, x, y_true, y_prediction, options,
    name)
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y_true,
    y_true.dtype or "float32", "float32", name .. "/y_true_int"),
    name .. "/y_true", "float32"), "float32", "float32",
    name .. "/y_true_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    y_prediction, y_prediction.dtype or "float32", "float32",
    name .. "/y_prediction_int"), name .. "/y_prediction", "float32"),
    "float32", "float32", name .. "/y_prediction_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0, name .. "/x_next",
    "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous, name .. "/x_difference",
    "float32")
  x_difference = tf.where(graph, tf.greater(graph, tf.abs(graph, x_difference,
    name .. "/x_absolute", "float32"), tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/nonzero", "float32"), x_difference,
    tf.constant(graph, 1e-12, name .. "/epsilon", "float32"),
    name .. "/safe_x_difference", "float32")
  local function slopes(values, suffix)
    local previous = tf.gather(graph, values, previous_index, 0,
      name .. "/" .. suffix .. "_previous", "float32", "int32")
    local following = tf.gather(graph, values, next_index, 0,
      name .. "/" .. suffix .. "_next", "float32", "int32")
    return tf.div(graph, tf.sub(graph, following, previous,
      name .. "/" .. suffix .. "_difference", "float32"), x_difference,
      name .. "/" .. suffix .. "_slopes", "float32")
  end
  return slopes(targets, "true"), slopes(predictions, "prediction")
end

function Losses.curve_slope_l1_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_l1_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.abs(graph, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Losses.CurveSlopeL1Loss = Losses.curve_slope_l1_loss

function Losses.curve_slope_l2_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_l2_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSlopeL2Loss = Losses.curve_slope_l2_loss

function Losses.curve_slope_rmse_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_rmse_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.CurveSlopeRMSELoss = Losses.curve_slope_rmse_loss

function Losses.curve_slope_cosine_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_cosine_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    predictions, name .. "/prediction_squared", "float32"), { 0 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/cosine_epsilon", "float32"), name .. "/denominator",
    "float32")
  local slope_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  slope_cosine = tf.maximum(graph, tf.minimum(graph, slope_cosine, tf.constant(graph, 1,
    name .. "/cosine_max", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    slope_cosine, name, "float32")
end

Losses.CurveSlopeCosineLoss = Losses.curve_slope_cosine_loss

function Losses.curve_curvature_l1_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_l1_loss"
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/curvature_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/curvature_next_indices", "int32")
  local function curvature(slopes, suffix)
    local previous = tf.gather(graph, slopes, previous_index, 0,
      name .. "/" .. suffix .. "_curvature_previous", "float32", "int32")
    local following = tf.gather(graph, slopes, next_index, 0,
      name .. "/" .. suffix .. "_curvature_next", "float32", "int32")
    return tf.sub(graph, following, previous, name .. "/" .. suffix .. "_second",
      "float32")
  end
  local target_curvature = curvature(targets, "true")
  local prediction_curvature = curvature(predictions, "prediction")
  local difference = tf.abs(graph, tf.sub(graph, prediction_curvature,
    target_curvature, name .. "/curvature_difference", "float32"),
    name .. "/curvature_absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Losses.CurveCurvatureL1Loss = Losses.curve_curvature_l1_loss

local function vector_loss_values(graph, target, prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, target,
    target.dtype or "float32", "float32", name .. "/target_int"),
    name .. "/target", "float32"), "float32", "float32",
    name .. "/target_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    prediction, prediction.dtype or "float32", "float32",
    name .. "/prediction_int"), name .. "/prediction", "float32"), "float32",
    "float32", name .. "/prediction_flat")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return targets, predictions, difference
end

function Losses.vector_l1_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_l1_loss"
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Losses.VectorL1Loss = Losses.vector_l1_loss

function Losses.vector_l2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_l2_loss"
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Losses.VectorL2Loss = Losses.vector_l2_loss

function Losses.vector_rmse_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_rmse_loss"
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.VectorRMSELoss = Losses.vector_rmse_loss

function Losses.vector_max_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_max_error"
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Losses.VectorMaxError = Losses.vector_max_error

function Losses.vector_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_cosine_loss"
  local targets, predictions = vector_loss_values(graph, target, prediction,
    name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    predictions, name .. "/prediction_squared", "float32"), { 0 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local vector_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  vector_cosine = tf.maximum(graph, tf.minimum(graph, vector_cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_loss", "float32"),
    vector_cosine, name, "float32")
end

Losses.VectorCosineLoss = Losses.vector_cosine_loss

local function matrix_loss_values(graph, target, prediction, name)
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return targets, predictions, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
end

function Losses.matrix_l1_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_l1_loss"
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Losses.MatrixL1Loss = Losses.matrix_l1_loss

function Losses.matrix_l2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_l2_loss"
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0, 1 }, name, "float32", false)
end

Losses.MatrixL2Loss = Losses.matrix_l2_loss

function Losses.matrix_frobenius_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_frobenius_loss"
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/frobenius_squared", "float32"), { 0, 1 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.MatrixFrobeniusLoss = Losses.matrix_frobenius_loss

function Losses.matrix_max_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_max_error"
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0, 1 }, name, "float32", false)
end

Losses.MatrixMaxError = Losses.matrix_max_error

function Losses.matrix_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_cosine_loss"
  local targets, predictions = matrix_loss_values(graph, target, prediction,
    name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0, 1 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0, 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    predictions, name .. "/prediction_squared", "float32"), { 0, 1 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local matrix_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  matrix_cosine = tf.maximum(graph, tf.minimum(graph, matrix_cosine,
    tf.constant(graph, 1, name .. "/cosine_max", "float32"),
    name .. "/cosine_min", "float32"), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/cosine_clamped", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    matrix_cosine, name, "float32")
end

Losses.MatrixCosineLoss = Losses.matrix_cosine_loss

function Losses.matrix_symmetry_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_symmetry_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  local transposed = tf.transpose(graph, values, { 1, 0 },
    name .. "/transposed", "float32")
  local difference = tf.sub(graph, values, transposed,
    name .. "/symmetry_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MatrixSymmetryLoss = Losses.matrix_symmetry_loss

function Losses.matrix_diagonal_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_loss"
  local size = options.size
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires a positive options.size", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local total = tf.reduce_sum(graph, tf.mul(graph, tf.square(graph,
    difference, name .. "/diagonal_squared", "float32"), identity,
    name .. "/diagonal_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  return tf.div(graph, total, tf.constant(graph, size, name .. "/size",
    "float32"), name, "float32")
end

Losses.MatrixDiagonalLoss = Losses.matrix_diagonal_loss

function Losses.matrix_off_diagonal_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_loss"
  local size = options.size
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.size >= 2", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, tf.square(graph,
    difference, name .. "/off_diagonal_squared", "float32"), mask,
    name .. "/masked_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  return tf.div(graph, total, tf.constant(graph, size * size - size,
    name .. "/count", "float32"), name, "float32")
end

Losses.MatrixOffDiagonalLoss = Losses.matrix_off_diagonal_loss

function Losses.matrix_l1_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_l1_regularization_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MatrixL1RegularizationLoss = Losses.matrix_l1_regularization_loss

function Losses.matrix_frobenius_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_frobenius_regularization_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/squared_sum",
    "float32", false), name, "float32")
end

Losses.MatrixFrobeniusRegularizationLoss =
  Losses.matrix_frobenius_regularization_loss

local function tensor_loss_values(graph, target, prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, target,
    target.dtype or "float32", "float32", name .. "/target_int"),
    name .. "/target", "float32"), "float32", "float32",
    name .. "/target_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    prediction, prediction.dtype or "float32", "float32",
    name .. "/prediction_int"), name .. "/prediction", "float32"), "float32",
    "float32", name .. "/prediction_flat")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return targets, predictions, difference
end

function Losses.tensor_l1_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_l1_loss"
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Losses.TensorL1Loss = Losses.tensor_l1_loss

function Losses.tensor_l2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_l2_loss"
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Losses.TensorL2Loss = Losses.tensor_l2_loss

function Losses.tensor_rmse_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_rmse_loss"
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Losses.TensorRMSELoss = Losses.tensor_rmse_loss

function Losses.tensor_max_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_max_error"
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Losses.TensorMaxError = Losses.tensor_max_error

function Losses.tensor_cosine_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_cosine_loss"
  local targets, predictions = tensor_loss_values(graph, target, prediction,
    name)
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0 }, name .. "/dot", "float32",
    false)
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  local prediction_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    predictions, name .. "/prediction_squared", "float32"), { 0 },
    name .. "/prediction_sum", "float32", false), name .. "/prediction_norm",
    "float32")
  local denominator = tf.add(graph, tf.mul(graph, target_norm,
    prediction_norm, name .. "/norm_product", "float32"), tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local tensor_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  tensor_cosine = tf.maximum(graph, tf.minimum(graph, tensor_cosine,
    tf.constant(graph, 1, name .. "/cosine_max", "float32"),
    name .. "/cosine_min", "float32"), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/cosine_clamped", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tensor_cosine, name, "float32")
end

Losses.TensorCosineLoss = Losses.tensor_cosine_loss

local function tensor_regularization_values(graph, tensor, name)
  return tensor_loss_values(graph, tensor, tensor, name)
end

function Losses.tensor_l1_regularization_loss(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_l1_regularization_loss"
  local values = tensor_regularization_values(graph, tensor, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.TensorL1RegularizationLoss =
  Losses.tensor_l1_regularization_loss

function Losses.tensor_l2_regularization_loss(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_l2_regularization_loss"
  local values = tensor_regularization_values(graph, tensor, name)
  return tf.reduce_mean(graph, tf.square(graph, values, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.TensorL2RegularizationLoss =
  Losses.tensor_l2_regularization_loss

function Losses.tensor_frobenius_regularization_loss(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_frobenius_regularization_loss"
  local values = tensor_regularization_values(graph, tensor, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/frobenius_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.TensorFrobeniusRegularizationLoss =
  Losses.tensor_frobenius_regularization_loss

function Losses.tensor_max_regularization_loss(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_max_regularization_loss"
  local values = tensor_regularization_values(graph, tensor, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.TensorMaxRegularizationLoss =
  Losses.tensor_max_regularization_loss

function Losses.tensor_range_regularization_loss(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_range_regularization_loss"
  local values = tensor_regularization_values(graph, tensor, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.TensorRangeRegularizationLoss =
  Losses.tensor_range_regularization_loss

local function vector_regularization_values(graph, vector, name)
  local values = vector_loss_values(graph, vector, vector, name)
  return values
end

function Losses.vector_l1_regularization_loss(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_l1_regularization_loss"
  local values = vector_regularization_values(graph, vector, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.VectorL1RegularizationLoss =
  Losses.vector_l1_regularization_loss

function Losses.vector_l2_regularization_loss(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_l2_regularization_loss"
  local values = vector_regularization_values(graph, vector, name)
  return tf.reduce_mean(graph, tf.square(graph, values, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.VectorL2RegularizationLoss =
  Losses.vector_l2_regularization_loss

function Losses.vector_euclidean_regularization_loss(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_euclidean_regularization_loss"
  local values = vector_regularization_values(graph, vector, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/euclidean_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.VectorEuclideanRegularizationLoss =
  Losses.vector_euclidean_regularization_loss

function Losses.vector_max_regularization_loss(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_max_regularization_loss"
  local values = vector_regularization_values(graph, vector, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.VectorMaxRegularizationLoss =
  Losses.vector_max_regularization_loss

function Losses.vector_range_regularization_loss(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_range_regularization_loss"
  local values = vector_regularization_values(graph, vector, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.VectorRangeRegularizationLoss =
  Losses.vector_range_regularization_loss

function Losses.tensor_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.TensorHuberLoss = Losses.tensor_huber_loss

function Losses.tensor_pseudo_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.TensorPseudoHuberLoss = Losses.tensor_pseudo_huber_loss

function Losses.tensor_log_cosh_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_log_cosh_loss"
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.TensorLogCoshLoss = Losses.tensor_log_cosh_loss

function Losses.tensor_charbonnier_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/epsilon_squared", "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.TensorCharbonnierLoss = Losses.tensor_charbonnier_loss

function Losses.tensor_pinball_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local _, _, difference = tensor_loss_values(graph, target, prediction, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.TensorPinballLoss = Losses.tensor_pinball_loss

function Losses.vector_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.VectorHuberLoss = Losses.vector_huber_loss

function Losses.vector_pseudo_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.VectorPseudoHuberLoss = Losses.vector_pseudo_huber_loss

function Losses.vector_log_cosh_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_log_cosh_loss"
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.VectorLogCoshLoss = Losses.vector_log_cosh_loss

function Losses.vector_charbonnier_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/epsilon_squared", "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.VectorCharbonnierLoss = Losses.vector_charbonnier_loss

function Losses.vector_pinball_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local _, _, difference = vector_loss_values(graph, target, prediction, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.VectorPinballLoss = Losses.vector_pinball_loss

function Losses.matrix_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0, 1 }, name, "float32", false)
end

Losses.MatrixHuberLoss = Losses.matrix_huber_loss

function Losses.matrix_pseudo_huber_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0, 1 }, name, "float32", false)
end

Losses.MatrixPseudoHuberLoss = Losses.matrix_pseudo_huber_loss

function Losses.matrix_log_cosh_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_log_cosh_loss"
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0, 1 }, name, "float32", false)
end

Losses.MatrixLogCoshLoss = Losses.matrix_log_cosh_loss

function Losses.matrix_charbonnier_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/epsilon_squared", "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0, 1 }, name, "float32", false)
end

Losses.MatrixCharbonnierLoss = Losses.matrix_charbonnier_loss

function Losses.matrix_pinball_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local _, _, difference = matrix_loss_values(graph, target, prediction, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0, 1 }, name, "float32", false)
end

Losses.MatrixPinballLoss = Losses.matrix_pinball_loss

function Losses.curve_huber_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.CurveHuberLoss = Losses.curve_huber_loss

function Losses.curve_pseudo_huber_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurvePseudoHuberLoss = Losses.curve_pseudo_huber_loss

function Losses.curve_log_cosh_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_log_cosh_loss"
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveLogCoshLoss = Losses.curve_log_cosh_loss

function Losses.curve_charbonnier_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/epsilon_squared", "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveCharbonnierLoss = Losses.curve_charbonnier_loss

function Losses.curve_pinball_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurvePinballLoss = Losses.curve_pinball_loss

local function curve_regularization_values(graph, y, name)
  return tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
end

function Losses.curve_l1_regularization_loss(graph, y, options)
  options = options or {}
  local name = options.name or "curve_l1_regularization_loss"
  local values = curve_regularization_values(graph, y, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveL1RegularizationLoss = Losses.curve_l1_regularization_loss

function Losses.curve_l2_regularization_loss(graph, y, options)
  options = options or {}
  local name = options.name or "curve_l2_regularization_loss"
  local values = curve_regularization_values(graph, y, name)
  return tf.reduce_mean(graph, tf.square(graph, values, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveL2RegularizationLoss = Losses.curve_l2_regularization_loss

function Losses.curve_euclidean_regularization_loss(graph, y, options)
  options = options or {}
  local name = options.name or "curve_euclidean_regularization_loss"
  local values = curve_regularization_values(graph, y, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/euclidean_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.CurveEuclideanRegularizationLoss =
  Losses.curve_euclidean_regularization_loss

function Losses.curve_max_regularization_loss(graph, y, options)
  options = options or {}
  local name = options.name or "curve_max_regularization_loss"
  local values = curve_regularization_values(graph, y, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveMaxRegularizationLoss = Losses.curve_max_regularization_loss

function Losses.curve_range_regularization_loss(graph, y, options)
  options = options or {}
  local name = options.name or "curve_range_regularization_loss"
  local values = curve_regularization_values(graph, y, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveRangeRegularizationLoss =
  Losses.curve_range_regularization_loss

function Losses.matrix_l2_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_l2_regularization_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  return tf.reduce_mean(graph, tf.square(graph, values, name .. "/squared",
    "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MatrixL2RegularizationLoss = Losses.matrix_l2_regularization_loss

function Losses.matrix_max_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_max_regularization_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MatrixMaxRegularizationLoss = Losses.matrix_max_regularization_loss

function Losses.matrix_range_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_range_regularization_loss"
  local values = matrix_loss_values(graph, matrix, matrix, name)
  local maximum = tf.reduce_max(graph, values, { 0, 1 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0, 1 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.MatrixRangeRegularizationLoss =
  Losses.matrix_range_regularization_loss

function Losses.matrix_diagonal_regularization_loss(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_regularization_loss"
  local size = options.size
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires a positive options.size", 3)
  end
  local values = matrix_loss_values(graph, matrix, matrix, name)
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local total = tf.reduce_sum(graph, tf.mul(graph, tf.square(graph, values,
    name .. "/squared", "float32"), identity, name .. "/diagonal_product",
    "float32"), { 0, 1 }, name .. "/total", "float32", false)
  return tf.div(graph, total, tf.constant(graph, size, name .. "/size",
    "float32"), name, "float32")
end

Losses.MatrixDiagonalRegularizationLoss =
  Losses.matrix_diagonal_regularization_loss

function Losses.matrix_off_diagonal_regularization_loss(graph, matrix,
    options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_regularization_loss"
  local size = options.size
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.size >= 2", 3)
  end
  local values = matrix_loss_values(graph, matrix, matrix, name)
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, tf.square(graph, values,
    name .. "/squared", "float32"), mask, name .. "/masked_product",
    "float32"), { 0, 1 }, name .. "/total", "float32", false)
  return tf.div(graph, total, tf.constant(graph, size * size - size,
    name .. "/count", "float32"), name, "float32")
end

Losses.MatrixOffDiagonalRegularizationLoss =
  Losses.matrix_off_diagonal_regularization_loss

function Losses.tensor_mape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_mape_loss"
  local targets, _, difference = tensor_loss_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.TensorMAPELoss = Losses.tensor_mape_loss

function Losses.tensor_smape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_smape_loss"
  local targets, predictions, difference = tensor_loss_values(graph, target,
    prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), absolute, name .. "/numerator", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32"), name .. "/denominator_sum",
    "float32")
  denominator = tf.add(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, numerator, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.TensorSMAPELoss = Losses.tensor_smape_loss

function Losses.tensor_r2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_r2_loss"
  local targets, _, difference = tensor_loss_values(graph, target, prediction,
    name)
  local mean_target = tf.reduce_mean(graph, targets, { 0 }, name .. "/mean",
    "float32", false)
  local centered = tf.sub(graph, targets, mean_target, name .. "/centered",
    "float32")
  local total = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 0 }, name .. "/total",
    "float32", false)
  local residual = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/residual_squared", "float32"), { 0 }, name .. "/residual",
    "float32", false)
  local denominator = tf.add(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, residual, denominator, name, "float32")
end

Losses.TensorR2Loss = Losses.tensor_r2_loss

function Losses.tensor_explained_variance_loss(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "tensor_explained_variance_loss"
  local targets, _, difference = tensor_loss_values(graph, target, prediction,
    name)
  local mean_error = tf.reduce_mean(graph, difference, { 0 },
    name .. "/mean_error", "float32", false)
  local centered_error = tf.sub(graph, difference, mean_error,
    name .. "/centered_error", "float32")
  local error_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_error, name .. "/error_squared", "float32"), { 0 },
    name .. "/error_variance", "float32", false)
  local mean_target = tf.reduce_mean(graph, targets, { 0 },
    name .. "/mean_target", "float32", false)
  local centered_target = tf.sub(graph, targets, mean_target,
    name .. "/centered_target", "float32")
  local target_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_target, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_variance", "float32", false)
  local denominator = tf.add(graph, target_variance, tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, error_variance, denominator, name, "float32")
end

Losses.TensorExplainedVarianceLoss =
  Losses.tensor_explained_variance_loss

function Losses.tensor_msle_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_msle_loss"
  local targets, predictions = tensor_loss_values(graph, target, prediction,
    name)
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local target_log = tf.log(graph, tf.add(graph, targets, one,
    name .. "/target_plus_one", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.add(graph, predictions, one,
    name .. "/prediction_plus_one", "float32"),
    name .. "/prediction_log", "float32")
  local difference = tf.sub(graph, prediction_log, target_log,
    name .. "/log_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.TensorMSLELoss = Losses.tensor_msle_loss

function Losses.vector_mape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_mape_loss"
  local targets, _, difference = vector_loss_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.VectorMAPELoss = Losses.vector_mape_loss

function Losses.vector_smape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_smape_loss"
  local targets, predictions, difference = vector_loss_values(graph, target,
    prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), absolute, name .. "/numerator", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32"), name .. "/denominator_sum",
    "float32")
  denominator = tf.add(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, numerator, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.VectorSMAPELoss = Losses.vector_smape_loss

function Losses.vector_r2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_r2_loss"
  local targets, _, difference = vector_loss_values(graph, target, prediction,
    name)
  local mean_target = tf.reduce_mean(graph, targets, { 0 }, name .. "/mean",
    "float32", false)
  local centered = tf.sub(graph, targets, mean_target, name .. "/centered",
    "float32")
  local total = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 0 }, name .. "/total",
    "float32", false)
  local residual = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/residual_squared", "float32"), { 0 }, name .. "/residual",
    "float32", false)
  local denominator = tf.add(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, residual, denominator, name, "float32")
end

Losses.VectorR2Loss = Losses.vector_r2_loss

function Losses.vector_explained_variance_loss(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "vector_explained_variance_loss"
  local targets, _, difference = vector_loss_values(graph, target, prediction,
    name)
  local mean_error = tf.reduce_mean(graph, difference, { 0 },
    name .. "/mean_error", "float32", false)
  local centered_error = tf.sub(graph, difference, mean_error,
    name .. "/centered_error", "float32")
  local error_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_error, name .. "/error_squared", "float32"), { 0 },
    name .. "/error_variance", "float32", false)
  local mean_target = tf.reduce_mean(graph, targets, { 0 },
    name .. "/mean_target", "float32", false)
  local centered_target = tf.sub(graph, targets, mean_target,
    name .. "/centered_target", "float32")
  local target_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_target, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_variance", "float32", false)
  local denominator = tf.add(graph, target_variance, tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, error_variance, denominator, name, "float32")
end

Losses.VectorExplainedVarianceLoss =
  Losses.vector_explained_variance_loss

function Losses.vector_msle_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_msle_loss"
  local targets, predictions = vector_loss_values(graph, target, prediction,
    name)
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local target_log = tf.log(graph, tf.add(graph, targets, one,
    name .. "/target_plus_one", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.add(graph, predictions, one,
    name .. "/prediction_plus_one", "float32"),
    name .. "/prediction_log", "float32")
  local difference = tf.sub(graph, prediction_log, target_log,
    name .. "/log_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.VectorMSLELoss = Losses.vector_msle_loss

function Losses.matrix_mape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_mape_loss"
  local targets, _, difference = matrix_loss_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0, 1 }, name, "float32", false)
end

Losses.MatrixMAPELoss = Losses.matrix_mape_loss

function Losses.matrix_smape_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_smape_loss"
  local targets, predictions, difference = matrix_loss_values(graph, target,
    prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), absolute, name .. "/numerator", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32"), name .. "/denominator_sum",
    "float32")
  denominator = tf.add(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, numerator, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0, 1 }, name, "float32", false)
end

Losses.MatrixSMAPELoss = Losses.matrix_smape_loss

function Losses.matrix_r2_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_r2_loss"
  local targets, _, difference = matrix_loss_values(graph, target, prediction,
    name)
  local mean_target = tf.reduce_mean(graph, targets, { 0, 1 }, name .. "/mean",
    "float32", false)
  local centered = tf.sub(graph, targets, mean_target, name .. "/centered",
    "float32")
  local total = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  local residual = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/residual_squared", "float32"), { 0, 1 }, name .. "/residual",
    "float32", false)
  local denominator = tf.add(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, residual, denominator, name, "float32")
end

Losses.MatrixR2Loss = Losses.matrix_r2_loss

function Losses.matrix_explained_variance_loss(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "matrix_explained_variance_loss"
  local targets, _, difference = matrix_loss_values(graph, target, prediction,
    name)
  local mean_error = tf.reduce_mean(graph, difference, { 0, 1 },
    name .. "/mean_error", "float32", false)
  local centered_error = tf.sub(graph, difference, mean_error,
    name .. "/centered_error", "float32")
  local error_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_error, name .. "/error_squared", "float32"), { 0, 1 },
    name .. "/error_variance", "float32", false)
  local mean_target = tf.reduce_mean(graph, targets, { 0, 1 },
    name .. "/mean_target", "float32", false)
  local centered_target = tf.sub(graph, targets, mean_target,
    name .. "/centered_target", "float32")
  local target_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_target, name .. "/target_squared", "float32"), { 0, 1 },
    name .. "/target_variance", "float32", false)
  local denominator = tf.add(graph, target_variance, tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, error_variance, denominator, name, "float32")
end

Losses.MatrixExplainedVarianceLoss =
  Losses.matrix_explained_variance_loss

function Losses.matrix_msle_loss(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_msle_loss"
  local targets, predictions = matrix_loss_values(graph, target, prediction,
    name)
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local target_log = tf.log(graph, tf.add(graph, targets, one,
    name .. "/target_plus_one", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.add(graph, predictions, one,
    name .. "/prediction_plus_one", "float32"),
    name .. "/prediction_log", "float32")
  local difference = tf.sub(graph, prediction_log, target_log,
    name .. "/log_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Losses.MatrixMSLELoss = Losses.matrix_msle_loss

function Losses.curve_mape_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_mape_loss"
  local targets = curve_regularization_values(graph, y_true,
    name .. "/target_value")
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.CurveMAPELoss = Losses.curve_mape_loss

function Losses.curve_smape_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_smape_loss"
  local targets = curve_regularization_values(graph, y_true,
    name .. "/target_value")
  local predictions = curve_regularization_values(graph, y_prediction,
    name .. "/prediction_value")
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), absolute, name .. "/numerator", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32"), name .. "/denominator_sum",
    "float32")
  denominator = tf.add(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, numerator, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Losses.CurveSMAPELoss = Losses.curve_smape_loss

function Losses.curve_r2_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_r2_loss"
  local targets = curve_regularization_values(graph, y_true,
    name .. "/target_value")
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local mean_target = tf.reduce_mean(graph, targets, { 0 }, name .. "/mean",
    "float32", false)
  local centered = tf.sub(graph, targets, mean_target, name .. "/centered",
    "float32")
  local total = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 0 }, name .. "/total",
    "float32", false)
  local residual = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/residual_squared", "float32"), { 0 }, name .. "/residual",
    "float32", false)
  local denominator = tf.add(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, residual, denominator, name, "float32")
end

Losses.CurveR2Loss = Losses.curve_r2_loss

function Losses.curve_explained_variance_loss(graph, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_explained_variance_loss"
  local targets = curve_regularization_values(graph, y_true,
    name .. "/target_value")
  local difference = curve_loss_values(graph, y_true, y_prediction, name)
  local mean_error = tf.reduce_mean(graph, difference, { 0 },
    name .. "/mean_error", "float32", false)
  local centered_error = tf.sub(graph, difference, mean_error,
    name .. "/centered_error", "float32")
  local error_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_error, name .. "/error_squared", "float32"), { 0 },
    name .. "/error_variance", "float32", false)
  local mean_target = tf.reduce_mean(graph, targets, { 0 },
    name .. "/mean_target", "float32", false)
  local centered_target = tf.sub(graph, targets, mean_target,
    name .. "/centered_target", "float32")
  local target_variance = tf.reduce_mean(graph, tf.square(graph,
    centered_target, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_variance", "float32", false)
  local denominator = tf.add(graph, target_variance, tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, error_variance, denominator, name, "float32")
end

Losses.CurveExplainedVarianceLoss =
  Losses.curve_explained_variance_loss

function Losses.curve_msle_loss(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_msle_loss"
  local targets = curve_regularization_values(graph, y_true,
    name .. "/target_value")
  local predictions = curve_regularization_values(graph, y_prediction,
    name .. "/prediction_value")
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local target_log = tf.log(graph, tf.add(graph, targets, one,
    name .. "/target_plus_one", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.add(graph, predictions, one,
    name .. "/prediction_plus_one", "float32"),
    name .. "/prediction_log", "float32")
  local difference = tf.sub(graph, prediction_log, target_log,
    name .. "/log_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveMSLELoss = Losses.curve_msle_loss

local function point_loss_distances(graph, points, options, name)
  local size = options.num_points
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_points >= 2", 3)
  end
  local values = tf.cast(graph, points, points.dtype or "float32", "float32",
    name .. "/points")
  local column = tf.expand_dims(graph, values, 1, name .. "/column",
    "float32")
  local row = tf.expand_dims(graph, values, 0, name .. "/row", "float32")
  local difference = tf.sub(graph, column, row, name .. "/difference",
    "float32")
  local squared = tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 2 }, name .. "/squared_sum", "float32",
    false)
  local distances = tf.sqrt(graph, squared, name .. "/distances", "float32")
  local identity = embedding_loss_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  return distances, mask
end

local function point_distance_mean_value(graph, distances, mask, name)
  local total = tf.reduce_sum(graph, tf.mul(graph, distances, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/total", "float32",
    false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/count_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name .. "/mean_value", "float32")
end

function Losses.point_distance_mean_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_mean_loss"
  local distances, mask = point_loss_distances(graph, points, options, name)
  return point_distance_mean_value(graph, distances, mask, name)
end

Losses.PointDistanceMeanLoss = Losses.point_distance_mean_loss

function Losses.point_distance_variance_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_variance_loss"
  local distances, mask = point_loss_distances(graph, points, options, name)
  local mean = point_distance_mean_value(graph, distances, mask,
    name .. "/mean")
  local difference = tf.sub(graph, distances, mean,
    name .. "/variance_difference", "float32")
  local squared = tf.mul(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), mask, name .. "/masked",
    "float32")
  local total = tf.reduce_sum(graph, squared, { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/variance_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Losses.PointDistanceVarianceLoss = Losses.point_distance_variance_loss

function Losses.point_distance_std_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_std_loss"
  local variance = Losses.point_distance_variance_loss(graph, points,
    { num_points = options.num_points, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Losses.PointDistanceStdLoss = Losses.point_distance_std_loss

function Losses.point_distance_max_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_max_loss"
  local distances, mask = point_loss_distances(graph, points, options, name)
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  local masked = tf.where(graph, condition, distances, tf.constant(graph,
    -1e9, name .. "/large_negative", "float32"), name .. "/masked", "float32")
  return tf.reduce_max(graph, masked, { 0, 1 }, name, "float32", false)
end

Losses.PointDistanceMaxLoss = Losses.point_distance_max_loss

function Losses.point_distance_min_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_min_loss"
  local distances, mask = point_loss_distances(graph, points, options, name)
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  local masked = tf.where(graph, condition, distances, tf.constant(graph,
    1e9, name .. "/large_positive", "float32"), name .. "/masked", "float32")
  return tf.reduce_min(graph, masked, { 0, 1 }, name, "float32", false)
end

Losses.PointDistanceMinLoss = Losses.point_distance_min_loss

local function point_geometry_loss_values(graph, points, options, name)
  local size = options.num_points
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires options.num_points >= 1", 3)
  end
  return tf.cast(graph, points, points.dtype or "float32", "float32",
    name .. "/points")
end

function Losses.point_centroid_norm_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_centroid_norm_loss"
  local values = point_geometry_loss_values(graph, points, options, name)
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, centroid,
    name .. "/centroid_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.PointCentroidNormLoss = Losses.point_centroid_norm_loss

function Losses.point_spread_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_spread_loss"
  local values = point_geometry_loss_values(graph, points, options, name)
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local centered = tf.sub(graph, values, centroid, name .. "/centered",
    "float32")
  local squared_distance = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 1 },
    name .. "/squared_distance", "float32", false)
  return tf.reduce_mean(graph, squared_distance, { 0 }, name, "float32", false)
end

Losses.PointSpreadLoss = Losses.point_spread_loss

function Losses.point_radius_max_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_radius_max_loss"
  local values = point_geometry_loss_values(graph, points, options, name)
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local centered = tf.sub(graph, values, centroid, name .. "/centered",
    "float32")
  local squared_distance = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 1 },
    name .. "/squared_distance", "float32", false)
  return tf.sqrt(graph, tf.reduce_max(graph, squared_distance, { 0 },
    name .. "/max_squared", "float32", false), name, "float32")
end

Losses.PointRadiusMaxLoss = Losses.point_radius_max_loss

function Losses.point_bbox_diagonal_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_bbox_diagonal_loss"
  local values = point_geometry_loss_values(graph, points, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  local extent = tf.sub(graph, maximum, minimum, name .. "/extent", "float32")
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, extent,
    name .. "/extent_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.PointBBoxDiagonalLoss = Losses.point_bbox_diagonal_loss

function Losses.point_bbox_volume_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_bbox_volume_loss"
  local values = point_geometry_loss_values(graph, points, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  local extent = tf.sub(graph, maximum, minimum, name .. "/extent", "float32")
  return tf.reduce_prod(graph, extent, { 0 }, name, "float32", false)
end

Losses.PointBBoxVolumeLoss = Losses.point_bbox_volume_loss

local function point_neighbor_loss_values(graph, points, options, name, nearest)
  local distances, mask = point_loss_distances(graph, points, options, name)
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  if nearest then
    local sentinel = tf.constant(graph, 1e9, name .. "/large_positive",
      "float32")
    local masked = tf.where(graph, condition, distances, sentinel,
      name .. "/masked", "float32")
    return tf.reduce_min(graph, masked, { 1 }, name .. "/nearest", "float32",
      false)
  end
  local sentinel = tf.constant(graph, -1e9, name .. "/large_negative",
    "float32")
  local masked = tf.where(graph, condition, distances, sentinel,
    name .. "/masked", "float32")
  return tf.reduce_max(graph, masked, { 1 }, name .. "/farthest", "float32",
    false)
end

function Losses.point_nearest_neighbor_mean_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_mean_loss"
  local values = point_neighbor_loss_values(graph, points, options, name, true)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Losses.PointNearestNeighborMeanLoss =
  Losses.point_nearest_neighbor_mean_loss

function Losses.point_nearest_neighbor_min_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_min_loss"
  local values = point_neighbor_loss_values(graph, points, options, name, true)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Losses.PointNearestNeighborMinLoss =
  Losses.point_nearest_neighbor_min_loss

function Losses.point_nearest_neighbor_max_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_max_loss"
  local values = point_neighbor_loss_values(graph, points, options, name, true)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Losses.PointNearestNeighborMaxLoss =
  Losses.point_nearest_neighbor_max_loss

function Losses.point_farthest_neighbor_mean_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_farthest_neighbor_mean_loss"
  local values = point_neighbor_loss_values(graph, points, options, name,
    false)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Losses.PointFarthestNeighborMeanLoss =
  Losses.point_farthest_neighbor_mean_loss

function Losses.point_farthest_neighbor_min_loss(graph, points, options)
  options = options or {}
  local name = options.name or "point_farthest_neighbor_min_loss"
  local values = point_neighbor_loss_values(graph, points, options, name,
    false)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Losses.PointFarthestNeighborMinLoss =
  Losses.point_farthest_neighbor_min_loss

function Losses.curve_slope_huber_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.CurveSlopeHuberLoss = Losses.curve_slope_huber_loss

function Losses.curve_slope_pseudo_huber_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSlopePseudoHuberLoss = Losses.curve_slope_pseudo_huber_loss

function Losses.curve_slope_log_cosh_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_log_cosh_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSlopeLogCoshLoss = Losses.curve_slope_log_cosh_loss

function Losses.curve_slope_charbonnier_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/charbonnier_epsilon_squared", "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/charbonnier_epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSlopeCharbonnierLoss = Losses.curve_slope_charbonnier_loss

function Losses.curve_slope_pinball_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSlopePinballLoss = Losses.curve_slope_pinball_loss

local function curve_curvature_loss_values(graph, x, y_true, y_prediction,
    options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/curvature_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/curvature_next_indices", "int32")
  local function curvature(slopes, suffix)
    local previous = tf.gather(graph, slopes, previous_index, 0,
      name .. "/" .. suffix .. "_curvature_previous", "float32", "int32")
    local following = tf.gather(graph, slopes, next_index, 0,
      name .. "/" .. suffix .. "_curvature_next", "float32", "int32")
    return tf.sub(graph, following, previous,
      name .. "/" .. suffix .. "_second_difference", "float32")
  end
  local target_curvature = curvature(targets, "true")
  local prediction_curvature = curvature(predictions, "prediction")
  local difference = tf.sub(graph, prediction_curvature, target_curvature,
    name .. "/curvature_difference", "float32")
  return target_curvature, prediction_curvature, difference
end

function Losses.curve_curvature_huber_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.CurveCurvatureHuberLoss = Losses.curve_curvature_huber_loss

function Losses.curve_curvature_pseudo_huber_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_curvature_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local _, _, difference = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveCurvaturePseudoHuberLoss =
  Losses.curve_curvature_pseudo_huber_loss

function Losses.curve_curvature_log_cosh_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_log_cosh_loss"
  local _, _, difference = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveCurvatureLogCoshLoss = Losses.curve_curvature_log_cosh_loss

function Losses.curve_curvature_charbonnier_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_curvature_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local _, _, difference = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/charbonnier_epsilon_squared", "float32"), name .. "/inner",
    "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/charbonnier_epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveCurvatureCharbonnierLoss =
  Losses.curve_curvature_charbonnier_loss

function Losses.curve_curvature_pinball_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local _, _, difference = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveCurvaturePinballLoss = Losses.curve_curvature_pinball_loss

function Losses.curve_slope_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_l1_regularization_loss"
  local slopes = curve_slope_loss_values(graph, x, y, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, slopes, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSlopeL1RegularizationLoss =
  Losses.curve_slope_l1_regularization_loss

function Losses.curve_slope_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_l2_regularization_loss"
  local slopes = curve_slope_loss_values(graph, x, y, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, slopes, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSlopeL2RegularizationLoss =
  Losses.curve_slope_l2_regularization_loss

function Losses.curve_slope_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_slope_euclidean_regularization_loss"
  local slopes = curve_slope_loss_values(graph, x, y, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, slopes,
    name .. "/euclidean_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.CurveSlopeEuclideanRegularizationLoss =
  Losses.curve_slope_euclidean_regularization_loss

function Losses.curve_slope_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_max_regularization_loss"
  local slopes = curve_slope_loss_values(graph, x, y, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, slopes, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSlopeMaxRegularizationLoss =
  Losses.curve_slope_max_regularization_loss

function Losses.curve_slope_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_range_regularization_loss"
  local slopes = curve_slope_loss_values(graph, x, y, y, options, name)
  local maximum = tf.reduce_max(graph, slopes, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, slopes, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveSlopeRangeRegularizationLoss =
  Losses.curve_slope_range_regularization_loss

function Losses.curve_curvature_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_l1_regularization_loss"
  local curvature = curve_curvature_loss_values(graph, x, y, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, curvature, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCurvatureL1RegularizationLoss =
  Losses.curve_curvature_l1_regularization_loss

function Losses.curve_curvature_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_l2_regularization_loss"
  local curvature = curve_curvature_loss_values(graph, x, y, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, curvature, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCurvatureL2RegularizationLoss =
  Losses.curve_curvature_l2_regularization_loss

function Losses.curve_curvature_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_euclidean_regularization_loss"
  local curvature = curve_curvature_loss_values(graph, x, y, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, curvature,
    name .. "/euclidean_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.CurveCurvatureEuclideanRegularizationLoss =
  Losses.curve_curvature_euclidean_regularization_loss

function Losses.curve_curvature_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_max_regularization_loss"
  local curvature = curve_curvature_loss_values(graph, x, y, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, curvature, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCurvatureMaxRegularizationLoss =
  Losses.curve_curvature_max_regularization_loss

function Losses.curve_curvature_range_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_range_regularization_loss"
  local curvature = curve_curvature_loss_values(graph, x, y, y, options, name)
  local maximum = tf.reduce_max(graph, curvature, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, curvature, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveCurvatureRangeRegularizationLoss =
  Losses.curve_curvature_range_regularization_loss

local function curve_polygon_loss_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 1 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = (index + 1) % length
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0, name .. "/x_next",
    "float32", "int32")
  local y_previous = tf.gather(graph, y_values, previous_index, 0,
    name .. "/y_previous", "float32", "int32")
  local y_next = tf.gather(graph, y_values, next_index, 0, name .. "/y_next",
    "float32", "int32")
  return x_previous, x_next, y_previous, y_next, x_values, y_values
end

function Losses.curve_signed_area_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_signed_area_regularization_loss"
  local x_previous, x_next, y_previous, y_next = curve_polygon_loss_values(
    graph, x, y, options, name)
  local cross = tf.sub(graph, tf.mul(graph, x_previous, y_next,
    name .. "/forward", "float32"), tf.mul(graph, x_next, y_previous,
    name .. "/backward", "float32"), name .. "/cross", "float32")
  local total = tf.reduce_sum(graph, cross, { 0 }, name .. "/total",
    "float32", false)
  local area = tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name .. "/area", "float32")
  return tf.abs(graph, area, name, "float32")
end

Losses.CurveSignedAreaRegularizationLoss =
  Losses.curve_signed_area_regularization_loss

function Losses.curve_centroid_x_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_x_regularization_loss"
  local _, _, _, _, x_values = curve_polygon_loss_values(graph, x, y, options,
    name)
  local centroid = tf.reduce_mean(graph, x_values, { 0 },
    name .. "/centroid", "float32", false)
  return tf.abs(graph, centroid, name, "float32")
end

Losses.CurveCentroidXRegularizationLoss =
  Losses.curve_centroid_x_regularization_loss

function Losses.curve_centroid_y_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_y_regularization_loss"
  local _, _, _, _, _, y_values = curve_polygon_loss_values(graph, x, y,
    options, name)
  local centroid = tf.reduce_mean(graph, y_values, { 0 },
    name .. "/centroid", "float32", false)
  return tf.abs(graph, centroid, name, "float32")
end

Losses.CurveCentroidYRegularizationLoss =
  Losses.curve_centroid_y_regularization_loss

function Losses.curve_centroid_norm_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_norm_regularization_loss"
  local centroid_x = Losses.curve_centroid_x_regularization_loss(graph, x, y,
    { length = options.length, name = name .. "/centroid_x" })
  local centroid_y = Losses.curve_centroid_y_regularization_loss(graph, x, y,
    { length = options.length, name = name .. "/centroid_y" })
  local squared = tf.add(graph, tf.square(graph, centroid_x,
    name .. "/x_squared", "float32"), tf.square(graph, centroid_y,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.sqrt(graph, squared, name, "float32")
end

Losses.CurveCentroidNormRegularizationLoss =
  Losses.curve_centroid_norm_regularization_loss

function Losses.curve_bbox_area_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_area_regularization_loss"
  local _, _, _, _, x_values, y_values = curve_polygon_loss_values(graph, x,
    y, options, name)
  local x_extent = tf.sub(graph, tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false), tf.reduce_min(graph, x_values,
    { 0 }, name .. "/x_minimum", "float32", false), name .. "/x_extent",
    "float32")
  local y_extent = tf.sub(graph, tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false), tf.reduce_min(graph, y_values,
    { 0 }, name .. "/y_minimum", "float32", false), name .. "/y_extent",
    "float32")
  return tf.abs(graph, tf.mul(graph, x_extent, y_extent, name .. "/area",
    "float32"), name, "float32")
end

Losses.CurveBBoxAreaRegularizationLoss =
  Losses.curve_bbox_area_regularization_loss

local function curve_polygon_pair_values(graph, x, y_true, y_prediction,
    options, name)
  local target_x_previous, target_x_next, target_y_previous,
    target_y_next, target_x, target_y = curve_polygon_loss_values(graph, x,
    y_true, options, name .. "/target")
  local prediction_x_previous, prediction_x_next, prediction_y_previous,
    prediction_y_next, prediction_x, prediction_y =
    curve_polygon_loss_values(graph, x, y_prediction, options,
      name .. "/prediction")
  local targets = {
    x_previous = target_x_previous,
    x_next = target_x_next,
    y_previous = target_y_previous,
    y_next = target_y_next,
    x = target_x,
    y = target_y,
  }
  local predictions = {
    x_previous = prediction_x_previous,
    x_next = prediction_x_next,
    y_previous = prediction_y_previous,
    y_next = prediction_y_next,
    x = prediction_x,
    y = prediction_y,
  }
  return targets, predictions
end

local function curve_polygon_signed_area_value(graph, values, name, suffix)
  local cross = tf.sub(graph, tf.mul(graph, values.x_previous,
    values.y_next, name .. "/" .. suffix .. "_forward", "float32"),
    tf.mul(graph, values.x_next, values.y_previous,
      name .. "/" .. suffix .. "_backward", "float32"),
    name .. "/" .. suffix .. "_cross", "float32")
  local total = tf.reduce_sum(graph, cross, { 0 },
    name .. "/" .. suffix .. "_total", "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5,
    name .. "/" .. suffix .. "_half", "float32"),
    name .. "/" .. suffix .. "_area", "float32")
end

local function curve_polygon_bbox_area_value(graph, values, name, suffix)
  local x_extent = tf.sub(graph, tf.reduce_max(graph, values.x, { 0 },
    name .. "/" .. suffix .. "_x_maximum", "float32", false),
    tf.reduce_min(graph, values.x, { 0 },
      name .. "/" .. suffix .. "_x_minimum", "float32", false),
    name .. "/" .. suffix .. "_x_extent", "float32")
  local y_extent = tf.sub(graph, tf.reduce_max(graph, values.y, { 0 },
    name .. "/" .. suffix .. "_y_maximum", "float32", false),
    tf.reduce_min(graph, values.y, { 0 },
      name .. "/" .. suffix .. "_y_minimum", "float32", false),
    name .. "/" .. suffix .. "_y_extent", "float32")
  return tf.mul(graph, x_extent, y_extent,
    name .. "/" .. suffix .. "_bbox_area", "float32")
end

function Losses.curve_signed_area_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_signed_area_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_area = curve_polygon_signed_area_value(graph, targets, name,
    "target")
  local prediction_area = curve_polygon_signed_area_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_area, target_area,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSignedAreaLoss = Losses.curve_signed_area_loss

function Losses.curve_centroid_y_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_centroid_y_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_centroid = tf.reduce_mean(graph, targets.y, { 0 },
    name .. "/target_centroid", "float32", false)
  local prediction_centroid = tf.reduce_mean(graph, predictions.y, { 0 },
    name .. "/prediction_centroid", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_centroid, target_centroid,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCentroidYLoss = Losses.curve_centroid_y_loss

function Losses.curve_centroid_norm_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_centroid_norm_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_x = tf.reduce_mean(graph, targets.x, { 0 },
    name .. "/target_x", "float32", false)
  local target_y = tf.reduce_mean(graph, targets.y, { 0 },
    name .. "/target_y", "float32", false)
  local prediction_x = tf.reduce_mean(graph, predictions.x, { 0 },
    name .. "/prediction_x", "float32", false)
  local prediction_y = tf.reduce_mean(graph, predictions.y, { 0 },
    name .. "/prediction_y", "float32", false)
  local target_norm = tf.sqrt(graph, tf.add(graph, tf.square(graph, target_x,
    name .. "/target_x_squared", "float32"), tf.square(graph, target_y,
    name .. "/target_y_squared", "float32"), name .. "/target_squared_sum",
    "float32"), name .. "/target_norm", "float32")
  local prediction_norm = tf.sqrt(graph, tf.add(graph, tf.square(graph,
    prediction_x, name .. "/prediction_x_squared", "float32"),
    tf.square(graph, prediction_y, name .. "/prediction_y_squared",
    "float32"), name .. "/prediction_squared_sum", "float32"),
    name .. "/prediction_norm", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_norm, target_norm,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCentroidNormLoss = Losses.curve_centroid_norm_loss

function Losses.curve_bbox_area_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_bbox_area_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_area = curve_polygon_bbox_area_value(graph, targets, name,
    "target")
  local prediction_area = curve_polygon_bbox_area_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_area, target_area,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxAreaLoss = Losses.curve_bbox_area_loss

function Losses.curve_bbox_height_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_height_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_height = tf.sub(graph, tf.reduce_max(graph, targets.y, { 0 },
    name .. "/target_maximum", "float32", false),
    tf.reduce_min(graph, targets.y, { 0 }, name .. "/target_minimum",
      "float32", false), name .. "/target_height", "float32")
  local prediction_height = tf.sub(graph, tf.reduce_max(graph,
    predictions.y, { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions.y, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_height", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_height, target_height,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxHeightLoss = Losses.curve_bbox_height_loss

local function curve_bbox_pair_extents(graph, targets, predictions, name)
  local function extents(values, suffix)
    local x_extent = tf.sub(graph, tf.reduce_max(graph, values.x, { 0 },
      name .. "/" .. suffix .. "_x_maximum", "float32", false),
      tf.reduce_min(graph, values.x, { 0 },
        name .. "/" .. suffix .. "_x_minimum", "float32", false),
      name .. "/" .. suffix .. "_x_extent", "float32")
    local y_extent = tf.sub(graph, tf.reduce_max(graph, values.y, { 0 },
      name .. "/" .. suffix .. "_y_maximum", "float32", false),
      tf.reduce_min(graph, values.y, { 0 },
        name .. "/" .. suffix .. "_y_minimum", "float32", false),
      name .. "/" .. suffix .. "_y_extent", "float32")
    return x_extent, y_extent
  end
  local target_width, target_height = extents(targets, "target")
  local prediction_width, prediction_height = extents(predictions, "prediction")
  return target_width, target_height, prediction_width, prediction_height
end

function Losses.curve_bbox_width_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_bbox_width_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_width, _, prediction_width = curve_bbox_pair_extents(graph,
    targets, predictions, name)
  return tf.abs(graph, tf.sub(graph, prediction_width, target_width,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxWidthLoss = Losses.curve_bbox_width_loss

function Losses.curve_bbox_perimeter_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_perimeter_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_width, target_height, prediction_width, prediction_height =
    curve_bbox_pair_extents(graph, targets, predictions, name)
  local two = tf.constant(graph, 2, name .. "/two", "float32")
  local target_perimeter = tf.mul(graph, two, tf.add(graph, target_width,
    target_height, name .. "/target_sum", "float32"),
    name .. "/target_perimeter", "float32")
  local prediction_perimeter = tf.mul(graph, two, tf.add(graph,
    prediction_width, prediction_height, name .. "/prediction_sum",
    "float32"), name .. "/prediction_perimeter", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_perimeter, target_perimeter,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxPerimeterLoss = Losses.curve_bbox_perimeter_loss

function Losses.curve_bbox_diagonal_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_diagonal_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_width, target_height, prediction_width, prediction_height =
    curve_bbox_pair_extents(graph, targets, predictions, name)
  local target_diagonal = tf.sqrt(graph, tf.add(graph, tf.square(graph,
    target_width, name .. "/target_width_squared", "float32"),
    tf.square(graph, target_height, name .. "/target_height_squared",
      "float32"), name .. "/target_squared_sum", "float32"),
    name .. "/target_diagonal", "float32")
  local prediction_diagonal = tf.sqrt(graph, tf.add(graph, tf.square(graph,
    prediction_width, name .. "/prediction_width_squared", "float32"),
    tf.square(graph, prediction_height,
      name .. "/prediction_height_squared", "float32"),
    name .. "/prediction_squared_sum", "float32"),
    name .. "/prediction_diagonal", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_diagonal, target_diagonal,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxDiagonalLoss = Losses.curve_bbox_diagonal_loss

function Losses.curve_bbox_aspect_ratio_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_aspect_ratio_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_width, target_height, prediction_width, prediction_height =
    curve_bbox_pair_extents(graph, targets, predictions, name)
  local epsilon = tf.constant(graph, 1e-12, name .. "/epsilon", "float32")
  local target_minimum = tf.maximum(graph, tf.minimum(graph, target_width,
    target_height, name .. "/target_minimum", "float32"), epsilon,
    name .. "/target_safe_minimum", "float32")
  local target_ratio = tf.div(graph, tf.maximum(graph, target_width,
    target_height, name .. "/target_maximum", "float32"), target_minimum,
    name .. "/target_ratio", "float32")
  local prediction_minimum = tf.maximum(graph, tf.minimum(graph,
    prediction_width, prediction_height, name .. "/prediction_minimum",
    "float32"), epsilon, name .. "/prediction_safe_minimum", "float32")
  local prediction_ratio = tf.div(graph, tf.maximum(graph, prediction_width,
    prediction_height, name .. "/prediction_maximum", "float32"),
    prediction_minimum, name .. "/prediction_ratio", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_ratio, target_ratio,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxAspectRatioLoss = Losses.curve_bbox_aspect_ratio_loss

function Losses.curve_bbox_center_y_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_center_y_loss"
  local targets, predictions = curve_polygon_pair_values(graph, x, y_true,
    y_prediction, options, name)
  local target_center = tf.mul(graph, tf.add(graph, tf.reduce_max(graph,
    targets.y, { 0 }, name .. "/target_maximum", "float32", false),
    tf.reduce_min(graph, targets.y, { 0 }, name .. "/target_minimum",
      "float32", false), name .. "/target_sum", "float32"),
    tf.constant(graph, 0.5, name .. "/half", "float32"),
    name .. "/target_center", "float32")
  local prediction_center = tf.mul(graph, tf.add(graph, tf.reduce_max(graph,
    predictions.y, { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions.y, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_sum", "float32"), tf.constant(graph, 0.5,
    name .. "/half_prediction", "float32"), name .. "/prediction_center",
    "float32")
  return tf.abs(graph, tf.sub(graph, prediction_center, target_center,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveBBoxCenterYLoss = Losses.curve_bbox_center_y_loss

local function curve_segment_length_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/segment_x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0,
    name .. "/segment_x_next", "float32", "int32")
  local y_previous = tf.gather(graph, y_values, previous_index, 0,
    name .. "/segment_y_previous", "float32", "int32")
  local y_next = tf.gather(graph, y_values, next_index, 0,
    name .. "/segment_y_next", "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous,
    name .. "/segment_x_difference", "float32")
  local y_difference = tf.sub(graph, y_next, y_previous,
    name .. "/segment_y_difference", "float32")
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/segment_x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/segment_y_squared", "float32"), name .. "/segment_squared_sum",
    "float32")
  return tf.sqrt(graph, squared, name .. "/segment_lengths", "float32")
end

local function curve_segment_variance_value(graph, lengths, name, suffix)
  local mean = tf.reduce_mean(graph, lengths, { 0 },
    name .. "/" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, lengths, mean,
    name .. "/" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/" .. suffix .. "_variance", "float32", false)
end

local function curve_segment_std_value(graph, lengths, name, suffix)
  local variance = curve_segment_variance_value(graph, lengths, name, suffix)
  return tf.sqrt(graph, variance, name .. "/" .. suffix .. "_std", "float32")
end

function Losses.curve_segment_length_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_mean_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 }, name .. "/target_mean",
    "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentLengthMeanLoss = Losses.curve_segment_length_mean_loss

function Losses.curve_segment_length_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_max_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentLengthMaxLoss = Losses.curve_segment_length_max_loss

function Losses.curve_segment_length_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_min_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentLengthMinLoss = Losses.curve_segment_length_min_loss

function Losses.curve_segment_length_variance_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_variance_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_variance = curve_segment_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_segment_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentLengthVarianceLoss =
  Losses.curve_segment_length_variance_loss

function Losses.curve_segment_length_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_std_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_std = curve_segment_std_value(graph, targets, name, "target")
  local prediction_std = curve_segment_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentLengthStdLoss = Losses.curve_segment_length_std_loss

function Losses.curve_segment_length_l1_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_l1_regularization_loss"
  local lengths = curve_segment_length_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, lengths, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthL1RegularizationLoss =
  Losses.curve_segment_length_l1_regularization_loss

function Losses.curve_segment_length_l2_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_l2_regularization_loss"
  local lengths = curve_segment_length_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, lengths, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthL2RegularizationLoss =
  Losses.curve_segment_length_l2_regularization_loss

function Losses.curve_segment_length_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_segment_length_euclidean_regularization_loss"
  local lengths = curve_segment_length_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, lengths,
    name .. "/euclidean_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Losses.CurveSegmentLengthEuclideanRegularizationLoss =
  Losses.curve_segment_length_euclidean_regularization_loss

function Losses.curve_segment_length_max_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_length_max_regularization_loss"
  local lengths = curve_segment_length_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, lengths, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthMaxRegularizationLoss =
  Losses.curve_segment_length_max_regularization_loss

function Losses.curve_segment_length_range_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_segment_length_range_regularization_loss"
  local lengths = curve_segment_length_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, lengths, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, lengths, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveSegmentLengthRangeRegularizationLoss =
  Losses.curve_segment_length_range_regularization_loss

local function curve_segment_length_difference(graph, x, y_true, y_prediction,
    options, name)
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction")
  return tf.sub(graph, predictions, targets, name .. "/length_difference",
    "float32")
end

function Losses.curve_segment_length_huber_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local difference = curve_segment_length_difference(graph, x, y_true,
    y_prediction, options, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local quadratic = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/quadratic", "float32")
  local linear = tf.mul(graph, tf.constant(graph, delta, name .. "/delta",
    "float32"), tf.sub(graph, absolute, tf.constant(graph, 0.5 * delta,
    name .. "/half_delta", "float32"), name .. "/linear_difference",
    "float32"), name .. "/linear", "float32")
  local condition = tf.less_equal(graph, absolute, tf.constant(graph, delta,
    name .. "/threshold", "float32"), name .. "/condition", "float32")
  local selected = tf.where(graph, condition, quadratic, linear,
    name .. "/selected", "float32")
  return tf.reduce_mean(graph, selected, { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthHuberLoss =
  Losses.curve_segment_length_huber_loss

function Losses.curve_segment_length_pseudo_huber_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_pseudo_huber_loss"
  local delta = options.delta or 1
  if type(delta) ~= "number" or delta <= 0 then
    error(name .. " requires options.delta > 0", 3)
  end
  local difference = curve_segment_length_difference(graph, x, y_true,
    y_prediction, options, name)
  local scaled = tf.div(graph, difference, tf.constant(graph, delta,
    name .. "/delta", "float32"), name .. "/scaled", "float32")
  local inner = tf.add(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, scaled, name .. "/scaled_squared",
    "float32"), name .. "/inner", "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.mul(graph, tf.constant(graph, delta * delta,
    name .. "/delta_squared", "float32"), tf.sub(graph, root,
    tf.constant(graph, 1, name .. "/one_loss", "float32"),
    name .. "/offset", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthPseudoHuberLoss =
  Losses.curve_segment_length_pseudo_huber_loss

function Losses.curve_segment_length_log_cosh_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_log_cosh_loss"
  local difference = curve_segment_length_difference(graph, x, y_true,
    y_prediction, options, name)
  local cosh = tf.cosh(graph, difference, name .. "/cosh", "float32")
  local loss = tf.log(graph, cosh, name .. "/log_cosh", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthLogCoshLoss =
  Losses.curve_segment_length_log_cosh_loss

function Losses.curve_segment_length_charbonnier_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_charbonnier_loss"
  local epsilon = options.epsilon or 1e-3
  if type(epsilon) ~= "number" or epsilon < 0 then
    error(name .. " requires options.epsilon >= 0", 3)
  end
  local difference = curve_segment_length_difference(graph, x, y_true,
    y_prediction, options, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local inner = tf.add(graph, squared, tf.constant(graph, epsilon * epsilon,
    name .. "/charbonnier_epsilon_squared", "float32"), name .. "/inner",
    "float32")
  local root = tf.sqrt(graph, inner, name .. "/root", "float32")
  local loss = tf.sub(graph, root, tf.constant(graph, epsilon,
    name .. "/charbonnier_epsilon", "float32"), name .. "/loss", "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthCharbonnierLoss =
  Losses.curve_segment_length_charbonnier_loss

function Losses.curve_segment_length_pinball_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_pinball_loss"
  local quantile = options.quantile or 0.5
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " requires 0 <= options.quantile <= 1", 3)
  end
  local difference = curve_segment_length_difference(graph, x, y_true,
    y_prediction, options, name)
  local positive = tf.mul(graph, difference, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, difference, tf.constant(graph, quantile - 1,
    name .. "/negative_weight", "float32"), name .. "/negative", "float32")
  local loss = tf.maximum(graph, positive, negative, name .. "/loss",
    "float32")
  return tf.reduce_mean(graph, loss, { 0 }, name, "float32", false)
end

Losses.CurveSegmentLengthPinballLoss =
  Losses.curve_segment_length_pinball_loss

local function curve_curvature_variance_value(graph, curvature, name, suffix)
  local mean = tf.reduce_mean(graph, curvature, { 0 },
    name .. "/curvature_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, curvature, mean,
    name .. "/curvature_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/curvature_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/curvature_" .. suffix .. "_variance", "float32", false)
end

local function curve_curvature_std_value(graph, curvature, name, suffix)
  local variance = curve_curvature_variance_value(graph, curvature, name,
    suffix)
  return tf.sqrt(graph, variance, name .. "/curvature_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_curvature_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_mean_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCurvatureMeanLoss = Losses.curve_curvature_mean_loss

function Losses.curve_curvature_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_max_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCurvatureMaxLoss = Losses.curve_curvature_max_loss

function Losses.curve_curvature_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_min_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCurvatureMinLoss = Losses.curve_curvature_min_loss

function Losses.curve_curvature_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_variance_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_variance = curve_curvature_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_curvature_variance_value(graph,
    predictions, name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCurvatureVarianceLoss = Losses.curve_curvature_variance_loss

function Losses.curve_curvature_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_std_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_std = curve_curvature_std_value(graph, targets, name, "target")
  local prediction_std = curve_curvature_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCurvatureStdLoss = Losses.curve_curvature_std_loss

local function curve_slope_variance_value(graph, slopes, name, suffix)
  local mean = tf.reduce_mean(graph, slopes, { 0 },
    name .. "/slope_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, slopes, mean,
    name .. "/slope_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/slope_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/slope_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_slope_std_value(graph, slopes, name, suffix)
  local variance = curve_slope_variance_value(graph, slopes, name, suffix)
  return tf.sqrt(graph, variance, name .. "/slope_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_slope_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_mean_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSlopeMeanLoss = Losses.curve_slope_mean_loss

function Losses.curve_slope_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_max_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSlopeMaxLoss = Losses.curve_slope_max_loss

function Losses.curve_slope_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_min_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSlopeMinLoss = Losses.curve_slope_min_loss

function Losses.curve_slope_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_variance_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_variance = curve_slope_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_slope_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSlopeVarianceLoss = Losses.curve_slope_variance_loss

function Losses.curve_slope_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_slope_std_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  local target_std = curve_slope_std_value(graph, targets, name, "target")
  local prediction_std = curve_slope_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSlopeStdLoss = Losses.curve_slope_std_loss

local function curve_turning_angle_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local segment_previous_indices, segment_next_indices = {}, {}
  for index = 0, length - 2 do
    segment_previous_indices[#segment_previous_indices + 1] = index
    segment_next_indices[#segment_next_indices + 1] = index + 1
  end
  local segment_previous_index = tf.constant(graph,
    segment_previous_indices, name .. "/segment_previous_indices", "int32")
  local segment_next_index = tf.constant(graph, segment_next_indices,
    name .. "/segment_next_indices", "int32")
  local x_start = tf.gather(graph, x_values, segment_previous_index, 0,
    name .. "/segment_x_start", "float32", "int32")
  local x_end = tf.gather(graph, x_values, segment_next_index, 0,
    name .. "/segment_x_end", "float32", "int32")
  local y_start = tf.gather(graph, y_values, segment_previous_index, 0,
    name .. "/segment_y_start", "float32", "int32")
  local y_end = tf.gather(graph, y_values, segment_next_index, 0,
    name .. "/segment_y_end", "float32", "int32")
  local x_difference = tf.sub(graph, x_end, x_start,
    name .. "/segment_x_difference", "float32")
  local y_difference = tf.sub(graph, y_end, y_start,
    name .. "/segment_y_difference", "float32")
  local angle_previous_indices, angle_next_indices = {}, {}
  for index = 0, length - 3 do
    angle_previous_indices[#angle_previous_indices + 1] = index
    angle_next_indices[#angle_next_indices + 1] = index + 1
  end
  local angle_previous_index = tf.constant(graph, angle_previous_indices,
    name .. "/turning_previous_indices", "int32")
  local angle_next_index = tf.constant(graph, angle_next_indices,
    name .. "/turning_next_indices", "int32")
  local x_previous = tf.gather(graph, x_difference, angle_previous_index, 0,
    name .. "/turning_x_previous", "float32", "int32")
  local y_previous = tf.gather(graph, y_difference, angle_previous_index, 0,
    name .. "/turning_y_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_difference, angle_next_index, 0,
    name .. "/turning_x_next", "float32", "int32")
  local y_next = tf.gather(graph, y_difference, angle_next_index, 0,
    name .. "/turning_y_next", "float32", "int32")
  local dot = tf.add(graph, tf.mul(graph, x_previous, x_next,
    name .. "/turning_x_product", "float32"), tf.mul(graph, y_previous,
    y_next, name .. "/turning_y_product", "float32"),
    name .. "/turning_dot", "float32")
  local previous_norm = tf.sqrt(graph, tf.add(graph, tf.square(graph,
    x_previous, name .. "/turning_previous_x_squared", "float32"),
    tf.square(graph, y_previous, name .. "/turning_previous_y_squared",
      "float32"), name .. "/turning_previous_squared_sum", "float32"),
    name .. "/turning_previous_norm", "float32")
  local next_norm = tf.sqrt(graph, tf.add(graph, tf.square(graph, x_next,
    name .. "/turning_next_x_squared", "float32"), tf.square(graph, y_next,
    name .. "/turning_next_y_squared", "float32"),
    name .. "/turning_next_squared_sum", "float32"),
    name .. "/turning_next_norm", "float32")
  local denominator = tf.add(graph, tf.mul(graph, previous_norm, next_norm,
    name .. "/turning_norm_product", "float32"), tf.constant(graph, 1e-12,
    name .. "/turning_epsilon", "float32"), name .. "/turning_denominator",
    "float32")
  local turning_cosine = tf.div(graph, dot, denominator, name .. "/turning_cosine",
    "float32")
  turning_cosine = tf.maximum(graph, tf.minimum(graph, turning_cosine, tf.constant(graph, 1,
    name .. "/turning_one", "float32"), name .. "/turning_cosine_min",
    "float32"), tf.constant(graph, -1, name .. "/turning_minus_one",
    "float32"), name .. "/turning_cosine_clamped", "float32")
  return tf.acos(graph, turning_cosine, name .. "/turning_angle", "float32")
end

local function curve_turning_angle_variance_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/angle_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/angle_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/angle_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_turning_angle_std_value(graph, angles, name, suffix)
  local variance = curve_turning_angle_variance_value(graph, angles, name,
    suffix)
  return tf.sqrt(graph, variance, name .. "/angle_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_turning_angle_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_mean_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleMeanLoss = Losses.curve_turning_angle_mean_loss

function Losses.curve_turning_angle_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_max_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleMaxLoss = Losses.curve_turning_angle_max_loss

function Losses.curve_turning_angle_sum_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_sum_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_sum = tf.reduce_sum(graph, targets, { 0 },
    name .. "/target_sum", "float32", false)
  local prediction_sum = tf.reduce_sum(graph, predictions, { 0 },
    name .. "/prediction_sum", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_sum, target_sum,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleSumLoss = Losses.curve_turning_angle_sum_loss

function Losses.curve_turning_angle_variance_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_variance_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_variance = curve_turning_angle_variance_value(graph, targets,
    name, "target")
  local prediction_variance = curve_turning_angle_variance_value(graph,
    predictions, name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleVarianceLoss =
  Losses.curve_turning_angle_variance_loss

function Losses.curve_turning_angle_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_std_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_std = curve_turning_angle_std_value(graph, targets, name,
    "target")
  local prediction_std = curve_turning_angle_std_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleStdLoss = Losses.curve_turning_angle_std_loss

local function curve_turning_angle_energy_value(graph, angles, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, angles,
    name .. "/" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/" .. suffix .. "_energy", "float32", false)
end

local function curve_turning_angle_mad_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/" .. suffix .. "_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name .. "/" .. suffix .. "_mad",
    "float32", false)
end

local function curve_turning_angle_cv_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/" .. suffix .. "_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/" .. suffix .. "_epsilon", "float32"),
    name .. "/" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/" .. suffix .. "_cv", "float32")
end

function Losses.curve_turning_angle_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_min_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_stat_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_stat_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleMinLoss = Losses.curve_turning_angle_min_loss

function Losses.curve_turning_angle_energy_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_energy_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_energy = curve_turning_angle_energy_value(graph, targets, name,
    "target_stat")
  local prediction_energy = curve_turning_angle_energy_value(graph,
    predictions, name, "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleEnergyLoss = Losses.curve_turning_angle_energy_loss

function Losses.curve_turning_angle_mad_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_mad_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mad = curve_turning_angle_mad_value(graph, targets, name,
    "target_stat")
  local prediction_mad = curve_turning_angle_mad_value(graph, predictions,
    name, "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleMADLoss = Losses.curve_turning_angle_mad_loss

function Losses.curve_turning_angle_cv_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_cv_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_cv = curve_turning_angle_cv_value(graph, targets, name,
    "target_stat")
  local prediction_cv = curve_turning_angle_cv_value(graph, predictions, name,
    "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleCVLoss = Losses.curve_turning_angle_cv_loss

function Losses.curve_turning_angle_range_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_turning_angle_range_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_stat_max", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_stat_min", "float32", false),
    name .. "/target_stat_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_stat_max", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_stat_min", "float32", false),
    name .. "/prediction_stat_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveTurningAngleRangeLoss = Losses.curve_turning_angle_range_loss

local function curve_segment_angle_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/segment_x_previous", "float32", "int32")
  local y_previous = tf.gather(graph, y_values, previous_index, 0,
    name .. "/segment_y_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0,
    name .. "/segment_x_next", "float32", "int32")
  local y_next = tf.gather(graph, y_values, next_index, 0,
    name .. "/segment_y_next", "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous,
    name .. "/segment_x_difference", "float32")
  local y_difference = tf.sub(graph, y_next, y_previous,
    name .. "/segment_y_difference", "float32")
  return tf.atan2(graph, y_difference, x_difference,
    name .. "/segment_angle", "float32")
end

local function curve_segment_angle_variance_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/" .. suffix .. "_variance", "float32", false)
end

local function curve_segment_angle_std_value(graph, angles, name, suffix)
  local variance = curve_segment_angle_variance_value(graph, angles, name,
    suffix)
  return tf.sqrt(graph, variance, name .. "/" .. suffix .. "_std", "float32")
end

function Losses.curve_segment_angle_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_mean_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_stat_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_stat_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleMeanLoss = Losses.curve_segment_angle_mean_loss

function Losses.curve_segment_angle_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_max_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_stat_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_stat_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleMaxLoss = Losses.curve_segment_angle_max_loss

function Losses.curve_segment_angle_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_min_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_stat_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_stat_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleMinLoss = Losses.curve_segment_angle_min_loss

function Losses.curve_segment_angle_variance_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_variance_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_variance = curve_segment_angle_variance_value(graph, targets,
    name, "target_stat")
  local prediction_variance = curve_segment_angle_variance_value(graph,
    predictions, name, "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleVarianceLoss =
  Losses.curve_segment_angle_variance_loss

function Losses.curve_segment_angle_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_std_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_std = curve_segment_angle_std_value(graph, targets, name,
    "target_stat")
  local prediction_std = curve_segment_angle_std_value(graph, predictions,
    name, "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleStdLoss = Losses.curve_segment_angle_std_loss

local function curve_segment_angle_energy_value(graph, angles, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, angles,
    name .. "/angle_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/angle_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_segment_angle_mad_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/angle_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/angle_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/angle_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_segment_angle_cv_value(graph, angles, name, suffix)
  local mean = tf.reduce_mean(graph, angles, { 0 },
    name .. "/angle_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/angle_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/angle_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/angle_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/angle_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/angle_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/angle_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/angle_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_segment_angle_range_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_range_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleRangeLoss = Losses.curve_segment_angle_range_loss

function Losses.curve_segment_angle_energy_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_energy_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_energy = curve_segment_angle_energy_value(graph, targets, name,
    "target")
  local prediction_energy = curve_segment_angle_energy_value(graph,
    predictions, name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleEnergyLoss = Losses.curve_segment_angle_energy_loss

function Losses.curve_segment_angle_mad_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_mad_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mad = curve_segment_angle_mad_value(graph, targets, name,
    "target")
  local prediction_mad = curve_segment_angle_mad_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleMADLoss = Losses.curve_segment_angle_mad_loss

function Losses.curve_segment_angle_cv_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_cv_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_cv = curve_segment_angle_cv_value(graph, targets, name,
    "target")
  local prediction_cv = curve_segment_angle_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleCVLoss = Losses.curve_segment_angle_cv_loss

function Losses.curve_segment_angle_absolute_mean_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_absolute_mean_loss"
  local targets = curve_segment_angle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_segment_angle_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSegmentAngleAbsoluteMeanLoss =
  Losses.curve_segment_angle_absolute_mean_loss

function Losses.curve_segment_angle_l1_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_l1_regularization_loss"
  local angles = curve_segment_angle_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, angles,
    name .. "/reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentAngleL1RegularizationLoss =
  Losses.curve_segment_angle_l1_regularization_loss

function Losses.curve_segment_angle_l2_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_l2_regularization_loss"
  local angles = curve_segment_angle_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, angles,
    name .. "/reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentAngleL2RegularizationLoss =
  Losses.curve_segment_angle_l2_regularization_loss

function Losses.curve_segment_angle_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_segment_angle_euclidean_regularization_loss"
  local angles = curve_segment_angle_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, angles,
    name .. "/reg_euclidean_squared", "float32"), { 0 },
    name .. "/reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveSegmentAngleEuclideanRegularizationLoss =
  Losses.curve_segment_angle_euclidean_regularization_loss

function Losses.curve_segment_angle_max_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_max_regularization_loss"
  local angles = curve_segment_angle_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, angles,
    name .. "/reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSegmentAngleMaxRegularizationLoss =
  Losses.curve_segment_angle_max_regularization_loss

function Losses.curve_segment_angle_range_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_segment_angle_range_regularization_loss"
  local angles = curve_segment_angle_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, angles, { 0 }, name .. "/reg_maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, angles, { 0 }, name .. "/reg_minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveSegmentAngleRangeRegularizationLoss =
  Losses.curve_segment_angle_range_regularization_loss

local function curve_speed_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local x_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, x,
    x.dtype or "float32", "float32", name .. "/x_int"), name .. "/x",
    "float32"), "float32", "float32", name .. "/x_flat")
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 2 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices, name .. "/next_indices",
    "int32")
  local x_previous = tf.gather(graph, x_values, previous_index, 0,
    name .. "/speed_x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0,
    name .. "/speed_x_next", "float32", "int32")
  local y_previous = tf.gather(graph, y_values, previous_index, 0,
    name .. "/speed_y_previous", "float32", "int32")
  local y_next = tf.gather(graph, y_values, next_index, 0,
    name .. "/speed_y_next", "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous,
    name .. "/speed_x_difference", "float32")
  local y_difference = tf.sub(graph, y_next, y_previous,
    name .. "/speed_y_difference", "float32")
  local absolute_x = tf.abs(graph, x_difference,
    name .. "/speed_absolute_x", "float32")
  local safe_x = tf.where(graph, tf.greater(graph, absolute_x,
    tf.constant(graph, 0, name .. "/speed_zero", "float32"),
    name .. "/speed_nonzero", "float32"), absolute_x, tf.constant(graph,
    1e-12, name .. "/speed_epsilon", "float32"), name .. "/speed_safe_x",
    "float32")
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/speed_x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/speed_y_squared", "float32"), name .. "/speed_squared_sum",
    "float32")
  local segment_length = tf.sqrt(graph, squared, name .. "/speed_length",
    "float32")
  return tf.div(graph, segment_length, safe_x, name .. "/speeds", "float32")
end

local function curve_speed_variance_value(graph, speeds, name, suffix)
  local mean = tf.reduce_mean(graph, speeds, { 0 },
    name .. "/" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/" .. suffix .. "_variance", "float32", false)
end

local function curve_speed_std_value(graph, speeds, name, suffix)
  local variance = curve_speed_variance_value(graph, speeds, name, suffix)
  return tf.sqrt(graph, variance, name .. "/" .. suffix .. "_std", "float32")
end

function Losses.curve_speed_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_mean_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedMeanLoss = Losses.curve_speed_mean_loss

function Losses.curve_speed_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_max_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedMaxLoss = Losses.curve_speed_max_loss

function Losses.curve_speed_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_min_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedMinLoss = Losses.curve_speed_min_loss

function Losses.curve_speed_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_variance_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_speed_variance_value(graph, targets, name,
    "target_stat")
  local prediction_variance = curve_speed_variance_value(graph, predictions,
    name, "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedVarianceLoss = Losses.curve_speed_variance_loss

function Losses.curve_speed_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_std_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_speed_std_value(graph, targets, name, "target_stat")
  local prediction_std = curve_speed_std_value(graph, predictions, name,
    "prediction_stat")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedStdLoss = Losses.curve_speed_std_loss

function Losses.curve_speed_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_l1_regularization_loss"
  local speeds = curve_speed_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, speeds, name .. "/reg_absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSpeedL1RegularizationLoss =
  Losses.curve_speed_l1_regularization_loss

function Losses.curve_speed_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_l2_regularization_loss"
  local speeds = curve_speed_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, speeds, name .. "/reg_squared",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSpeedL2RegularizationLoss =
  Losses.curve_speed_l2_regularization_loss

function Losses.curve_speed_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_speed_euclidean_regularization_loss"
  local speeds = curve_speed_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, speeds,
    name .. "/reg_euclidean_squared", "float32"), { 0 },
    name .. "/reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveSpeedEuclideanRegularizationLoss =
  Losses.curve_speed_euclidean_regularization_loss

function Losses.curve_speed_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_max_regularization_loss"
  local speeds = curve_speed_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, speeds, name .. "/reg_absolute",
    "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSpeedMaxRegularizationLoss =
  Losses.curve_speed_max_regularization_loss

function Losses.curve_speed_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_range_regularization_loss"
  local speeds = curve_speed_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, speeds, { 0 }, name .. "/reg_maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, speeds, { 0 }, name .. "/reg_minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveSpeedRangeRegularizationLoss =
  Losses.curve_speed_range_regularization_loss

local function curve_speed_energy_value(graph, speeds, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, speeds,
    name .. "/speed_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/speed_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_speed_mad_value(graph, speeds, name, suffix)
  local mean = tf.reduce_mean(graph, speeds, { 0 },
    name .. "/speed_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/speed_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/speed_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/speed_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_speed_cv_value(graph, speeds, name, suffix)
  local mean = tf.reduce_mean(graph, speeds, { 0 },
    name .. "/speed_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/speed_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/speed_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/speed_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/speed_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/speed_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/speed_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/speed_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/speed_metric_" .. suffix .. "_cv", "float32")
end

local function curve_speed_ratio_value(graph, speeds, name, suffix)
  local maximum = tf.reduce_max(graph, speeds, { 0 },
    name .. "/speed_metric_" .. suffix .. "_maximum", "float32", false)
  local mean = tf.reduce_mean(graph, speeds, { 0 },
    name .. "/speed_metric_" .. suffix .. "_mean", "float32", false)
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/speed_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/speed_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/speed_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, maximum, denominator,
    name .. "/speed_metric_" .. suffix .. "_ratio", "float32")
end

function Losses.curve_speed_range_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_range_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedRangeLoss = Losses.curve_speed_range_loss

function Losses.curve_speed_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_energy_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_speed_energy_value(graph, targets, name,
    "target")
  local prediction_energy = curve_speed_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedEnergyLoss = Losses.curve_speed_energy_loss

function Losses.curve_speed_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_mad_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_speed_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_speed_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedMADLoss = Losses.curve_speed_mad_loss

function Losses.curve_speed_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_speed_cv_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_speed_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_speed_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedCVLoss = Losses.curve_speed_cv_loss

function Losses.curve_speed_ratio_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_ratio_loss"
  local targets = curve_speed_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_ratio = curve_speed_ratio_value(graph, targets, name, "target")
  local prediction_ratio = curve_speed_ratio_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_ratio, target_ratio,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSpeedRatioLoss = Losses.curve_speed_ratio_loss

local function curve_acceleration_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local speeds = curve_speed_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/accel_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/accel_next_indices", "int32")
  local previous = tf.gather(graph, speeds, previous_index, 0,
    name .. "/accel_previous_speed", "float32", "int32")
  local following = tf.gather(graph, speeds, next_index, 0,
    name .. "/accel_next_speed", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/accelerations",
    "float32")
end

local function curve_acceleration_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/accel_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/accel_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_acceleration_std_value(graph, values, name, suffix)
  local variance = curve_acceleration_variance_value(graph, values, name,
    suffix)
  return tf.sqrt(graph, variance, name .. "/accel_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_acceleration_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_mean_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationMeanLoss = Losses.curve_acceleration_mean_loss

function Losses.curve_acceleration_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_max_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationMaxLoss = Losses.curve_acceleration_max_loss

function Losses.curve_acceleration_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_min_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationMinLoss = Losses.curve_acceleration_min_loss

function Losses.curve_acceleration_variance_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_acceleration_variance_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_variance = curve_acceleration_variance_value(graph, targets,
    name, "target")
  local prediction_variance = curve_acceleration_variance_value(graph,
    predictions, name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationVarianceLoss =
  Losses.curve_acceleration_variance_loss

function Losses.curve_acceleration_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_std_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_std = curve_acceleration_std_value(graph, targets, name,
    "target")
  local prediction_std = curve_acceleration_std_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationStdLoss = Losses.curve_acceleration_std_loss

local function curve_acceleration_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/accel_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/accel_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_acceleration_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/accel_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/accel_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_acceleration_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/accel_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/accel_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/accel_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/accel_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/accel_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/accel_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/accel_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_acceleration_range_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_range_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationRangeLoss = Losses.curve_acceleration_range_loss

function Losses.curve_acceleration_energy_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_acceleration_energy_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_energy = curve_acceleration_energy_value(graph, targets, name,
    "target")
  local prediction_energy = curve_acceleration_energy_value(graph,
    predictions, name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationEnergyLoss =
  Losses.curve_acceleration_energy_loss

function Losses.curve_acceleration_mad_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_mad_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_mad = curve_acceleration_mad_value(graph, targets, name,
    "target")
  local prediction_mad = curve_acceleration_mad_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationMADLoss = Losses.curve_acceleration_mad_loss

function Losses.curve_acceleration_cv_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_cv_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_cv = curve_acceleration_cv_value(graph, targets, name,
    "target")
  local prediction_cv = curve_acceleration_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationCVLoss = Losses.curve_acceleration_cv_loss

function Losses.curve_acceleration_absolute_mean_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_acceleration_absolute_mean_loss"
  local targets = curve_acceleration_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_acceleration_values(graph, x, y_prediction,
    options, name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveAccelerationAbsoluteMeanLoss =
  Losses.curve_acceleration_absolute_mean_loss

function Losses.curve_acceleration_l1_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_l1_regularization_loss"
  local values = curve_acceleration_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/accel_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveAccelerationL1RegularizationLoss =
  Losses.curve_acceleration_l1_regularization_loss

function Losses.curve_acceleration_l2_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_l2_regularization_loss"
  local values = curve_acceleration_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/accel_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveAccelerationL2RegularizationLoss =
  Losses.curve_acceleration_l2_regularization_loss

function Losses.curve_acceleration_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_acceleration_euclidean_regularization_loss"
  local values = curve_acceleration_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/accel_reg_euclidean_squared", "float32"), { 0 },
    name .. "/accel_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveAccelerationEuclideanRegularizationLoss =
  Losses.curve_acceleration_euclidean_regularization_loss

function Losses.curve_acceleration_max_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_max_regularization_loss"
  local values = curve_acceleration_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/accel_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveAccelerationMaxRegularizationLoss =
  Losses.curve_acceleration_max_regularization_loss

function Losses.curve_acceleration_range_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_acceleration_range_regularization_loss"
  local values = curve_acceleration_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/accel_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/accel_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveAccelerationRangeRegularizationLoss =
  Losses.curve_acceleration_range_regularization_loss

local function curve_jerk_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 4 then
    error(name .. " requires options.length >= 4", 3)
  end
  local accelerations = curve_acceleration_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 4 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/jerk_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/jerk_next_indices", "int32")
  local previous = tf.gather(graph, accelerations, previous_index, 0,
    name .. "/jerk_previous_acceleration", "float32", "int32")
  local following = tf.gather(graph, accelerations, next_index, 0,
    name .. "/jerk_next_acceleration", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/jerks", "float32")
end

local function curve_jerk_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/jerk_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/jerk_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_jerk_std_value(graph, values, name, suffix)
  local variance = curve_jerk_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance, name .. "/jerk_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_jerk_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_mean_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkMeanLoss = Losses.curve_jerk_mean_loss

function Losses.curve_jerk_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_max_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkMaxLoss = Losses.curve_jerk_max_loss

function Losses.curve_jerk_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_min_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkMinLoss = Losses.curve_jerk_min_loss

function Losses.curve_jerk_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_jerk_variance_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_jerk_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_jerk_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkVarianceLoss = Losses.curve_jerk_variance_loss

function Losses.curve_jerk_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_std_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_jerk_std_value(graph, targets, name, "target")
  local prediction_std = curve_jerk_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkStdLoss = Losses.curve_jerk_std_loss

local function curve_jerk_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/jerk_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/jerk_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_jerk_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/jerk_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/jerk_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_jerk_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/jerk_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/jerk_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/jerk_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/jerk_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/jerk_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/jerk_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/jerk_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_jerk_range_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_range_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkRangeLoss = Losses.curve_jerk_range_loss

function Losses.curve_jerk_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_jerk_energy_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_jerk_energy_value(graph, targets, name, "target")
  local prediction_energy = curve_jerk_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkEnergyLoss = Losses.curve_jerk_energy_loss

function Losses.curve_jerk_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_mad_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_jerk_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_jerk_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkMADLoss = Losses.curve_jerk_mad_loss

function Losses.curve_jerk_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_jerk_cv_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_jerk_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_jerk_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkCVLoss = Losses.curve_jerk_cv_loss

function Losses.curve_jerk_absolute_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_jerk_absolute_mean_loss"
  local targets = curve_jerk_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_jerk_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveJerkAbsoluteMeanLoss =
  Losses.curve_jerk_absolute_mean_loss

function Losses.curve_jerk_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_l1_regularization_loss"
  local values = curve_jerk_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/jerk_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveJerkL1RegularizationLoss =
  Losses.curve_jerk_l1_regularization_loss

function Losses.curve_jerk_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_l2_regularization_loss"
  local values = curve_jerk_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/jerk_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveJerkL2RegularizationLoss =
  Losses.curve_jerk_l2_regularization_loss

function Losses.curve_jerk_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_jerk_euclidean_regularization_loss"
  local values = curve_jerk_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/jerk_reg_euclidean_squared", "float32"), { 0 },
    name .. "/jerk_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveJerkEuclideanRegularizationLoss =
  Losses.curve_jerk_euclidean_regularization_loss

function Losses.curve_jerk_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_max_regularization_loss"
  local values = curve_jerk_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/jerk_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveJerkMaxRegularizationLoss =
  Losses.curve_jerk_max_regularization_loss

function Losses.curve_jerk_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_range_regularization_loss"
  local values = curve_jerk_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/jerk_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/jerk_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveJerkRangeRegularizationLoss =
  Losses.curve_jerk_range_regularization_loss

local function curve_snap_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 5 then
    error(name .. " requires options.length >= 5", 3)
  end
  local jerks = curve_jerk_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 5 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/snap_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/snap_next_indices", "int32")
  local previous = tf.gather(graph, jerks, previous_index, 0,
    name .. "/snap_previous_jerk", "float32", "int32")
  local following = tf.gather(graph, jerks, next_index, 0,
    name .. "/snap_next_jerk", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/snaps", "float32")
end

local function curve_snap_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/snap_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/snap_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_snap_std_value(graph, values, name, suffix)
  local variance = curve_snap_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance, name .. "/snap_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_snap_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_mean_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapMeanLoss = Losses.curve_snap_mean_loss

function Losses.curve_snap_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_max_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapMaxLoss = Losses.curve_snap_max_loss

function Losses.curve_snap_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_min_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapMinLoss = Losses.curve_snap_min_loss

function Losses.curve_snap_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_snap_variance_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_snap_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_snap_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapVarianceLoss = Losses.curve_snap_variance_loss

function Losses.curve_snap_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_std_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_snap_std_value(graph, targets, name, "target")
  local prediction_std = curve_snap_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapStdLoss = Losses.curve_snap_std_loss

local function curve_snap_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/snap_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/snap_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_snap_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/snap_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/snap_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_snap_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/snap_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/snap_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/snap_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/snap_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/snap_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/snap_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/snap_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_snap_range_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_range_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapRangeLoss = Losses.curve_snap_range_loss

function Losses.curve_snap_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_snap_energy_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_snap_energy_value(graph, targets, name, "target")
  local prediction_energy = curve_snap_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapEnergyLoss = Losses.curve_snap_energy_loss

function Losses.curve_snap_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_mad_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_snap_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_snap_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapMADLoss = Losses.curve_snap_mad_loss

function Losses.curve_snap_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_snap_cv_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_snap_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_snap_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapCVLoss = Losses.curve_snap_cv_loss

function Losses.curve_snap_absolute_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_snap_absolute_mean_loss"
  local targets = curve_snap_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_snap_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveSnapAbsoluteMeanLoss =
  Losses.curve_snap_absolute_mean_loss

function Losses.curve_snap_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_l1_regularization_loss"
  local values = curve_snap_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/snap_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSnapL1RegularizationLoss =
  Losses.curve_snap_l1_regularization_loss

function Losses.curve_snap_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_l2_regularization_loss"
  local values = curve_snap_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/snap_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSnapL2RegularizationLoss =
  Losses.curve_snap_l2_regularization_loss

function Losses.curve_snap_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_snap_euclidean_regularization_loss"
  local values = curve_snap_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/snap_reg_euclidean_squared", "float32"), { 0 },
    name .. "/snap_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveSnapEuclideanRegularizationLoss =
  Losses.curve_snap_euclidean_regularization_loss

function Losses.curve_snap_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_max_regularization_loss"
  local values = curve_snap_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/snap_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveSnapMaxRegularizationLoss =
  Losses.curve_snap_max_regularization_loss

function Losses.curve_snap_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_range_regularization_loss"
  local values = curve_snap_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/snap_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/snap_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveSnapRangeRegularizationLoss =
  Losses.curve_snap_range_regularization_loss

local function curve_crackle_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 6 then
    error(name .. " requires options.length >= 6", 3)
  end
  local snaps = curve_snap_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 6 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/crackle_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/crackle_next_indices", "int32")
  local previous = tf.gather(graph, snaps, previous_index, 0,
    name .. "/crackle_previous_snap", "float32", "int32")
  local following = tf.gather(graph, snaps, next_index, 0,
    name .. "/crackle_next_snap", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/crackles", "float32")
end

local function curve_crackle_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/crackle_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/crackle_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_crackle_std_value(graph, values, name, suffix)
  local variance = curve_crackle_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance,
    name .. "/crackle_stat_" .. suffix .. "_std", "float32")
end

function Losses.curve_crackle_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_mean_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleMeanLoss = Losses.curve_crackle_mean_loss

function Losses.curve_crackle_max_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_max_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 },
    name .. "/target_max", "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleMaxLoss = Losses.curve_crackle_max_loss

function Losses.curve_crackle_min_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_min_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 },
    name .. "/target_min", "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleMinLoss = Losses.curve_crackle_min_loss

function Losses.curve_crackle_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_variance_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_crackle_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_crackle_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleVarianceLoss = Losses.curve_crackle_variance_loss

function Losses.curve_crackle_std_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_std_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_crackle_std_value(graph, targets, name, "target")
  local prediction_std = curve_crackle_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleStdLoss = Losses.curve_crackle_std_loss

local function curve_crackle_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/crackle_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/crackle_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_crackle_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/crackle_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/crackle_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_crackle_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/crackle_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/crackle_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/crackle_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/crackle_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/crackle_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/crackle_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/crackle_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_crackle_range_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_range_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleRangeLoss = Losses.curve_crackle_range_loss

function Losses.curve_crackle_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_energy_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_crackle_energy_value(graph, targets, name,
    "target")
  local prediction_energy = curve_crackle_energy_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleEnergyLoss = Losses.curve_crackle_energy_loss

function Losses.curve_crackle_mad_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_mad_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_crackle_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_crackle_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleMADLoss = Losses.curve_crackle_mad_loss

function Losses.curve_crackle_cv_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_cv_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_crackle_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_crackle_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleCVLoss = Losses.curve_crackle_cv_loss

function Losses.curve_crackle_absolute_mean_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_crackle_absolute_mean_loss"
  local targets = curve_crackle_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_crackle_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveCrackleAbsoluteMeanLoss =
  Losses.curve_crackle_absolute_mean_loss

function Losses.curve_crackle_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_l1_regularization_loss"
  local values = curve_crackle_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/crackle_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCrackleL1RegularizationLoss =
  Losses.curve_crackle_l1_regularization_loss

function Losses.curve_crackle_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_l2_regularization_loss"
  local values = curve_crackle_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/crackle_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCrackleL2RegularizationLoss =
  Losses.curve_crackle_l2_regularization_loss

function Losses.curve_crackle_euclidean_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_crackle_euclidean_regularization_loss"
  local values = curve_crackle_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/crackle_reg_euclidean_squared", "float32"), { 0 },
    name .. "/crackle_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveCrackleEuclideanRegularizationLoss =
  Losses.curve_crackle_euclidean_regularization_loss

function Losses.curve_crackle_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_max_regularization_loss"
  local values = curve_crackle_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/crackle_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveCrackleMaxRegularizationLoss =
  Losses.curve_crackle_max_regularization_loss

function Losses.curve_crackle_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_range_regularization_loss"
  local values = curve_crackle_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/crackle_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/crackle_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveCrackleRangeRegularizationLoss =
  Losses.curve_crackle_range_regularization_loss

local function curve_pop_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 7 then
    error(name .. " requires options.length >= 7", 3)
  end
  local crackles = curve_crackle_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 7 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/pop_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/pop_next_indices", "int32")
  local previous = tf.gather(graph, crackles, previous_index, 0,
    name .. "/pop_previous_crackle", "float32", "int32")
  local following = tf.gather(graph, crackles, next_index, 0,
    name .. "/pop_next_crackle", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/pops", "float32")
end

local function curve_pop_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/pop_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/pop_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_pop_std_value(graph, values, name, suffix)
  local variance = curve_pop_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance, name .. "/pop_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_pop_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_mean_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopMeanLoss = Losses.curve_pop_mean_loss

function Losses.curve_pop_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_max_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopMaxLoss = Losses.curve_pop_max_loss

function Losses.curve_pop_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_min_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopMinLoss = Losses.curve_pop_min_loss

function Losses.curve_pop_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_pop_variance_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_pop_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_pop_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopVarianceLoss = Losses.curve_pop_variance_loss

function Losses.curve_pop_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_std_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_pop_std_value(graph, targets, name, "target")
  local prediction_std = curve_pop_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopStdLoss = Losses.curve_pop_std_loss

local function curve_pop_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/pop_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/pop_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_pop_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/pop_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/pop_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_pop_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/pop_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/pop_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/pop_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/pop_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/pop_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/pop_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/pop_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_pop_range_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_range_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopRangeLoss = Losses.curve_pop_range_loss

function Losses.curve_pop_energy_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_energy_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_pop_energy_value(graph, targets, name, "target")
  local prediction_energy = curve_pop_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopEnergyLoss = Losses.curve_pop_energy_loss

function Losses.curve_pop_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_mad_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_pop_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_pop_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopMADLoss = Losses.curve_pop_mad_loss

function Losses.curve_pop_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_pop_cv_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_pop_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_pop_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopCVLoss = Losses.curve_pop_cv_loss

function Losses.curve_pop_absolute_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_pop_absolute_mean_loss"
  local targets = curve_pop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_pop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurvePopAbsoluteMeanLoss =
  Losses.curve_pop_absolute_mean_loss

function Losses.curve_pop_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_l1_regularization_loss"
  local values = curve_pop_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/pop_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurvePopL1RegularizationLoss = Losses.curve_pop_l1_regularization_loss

function Losses.curve_pop_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_l2_regularization_loss"
  local values = curve_pop_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/pop_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurvePopL2RegularizationLoss = Losses.curve_pop_l2_regularization_loss

function Losses.curve_pop_euclidean_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_euclidean_regularization_loss"
  local values = curve_pop_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/pop_reg_euclidean_squared", "float32"), { 0 },
    name .. "/pop_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurvePopEuclideanRegularizationLoss =
  Losses.curve_pop_euclidean_regularization_loss

function Losses.curve_pop_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_max_regularization_loss"
  local values = curve_pop_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/pop_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurvePopMaxRegularizationLoss = Losses.curve_pop_max_regularization_loss

function Losses.curve_pop_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_range_regularization_loss"
  local values = curve_pop_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/pop_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/pop_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurvePopRangeRegularizationLoss =
  Losses.curve_pop_range_regularization_loss

local function curve_drop_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 8 then
    error(name .. " requires options.length >= 8", 3)
  end
  local pops = curve_pop_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 8 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/drop_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/drop_next_indices", "int32")
  local previous = tf.gather(graph, pops, previous_index, 0,
    name .. "/drop_previous_pop", "float32", "int32")
  local following = tf.gather(graph, pops, next_index, 0,
    name .. "/drop_next_pop", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/drops", "float32")
end

local function curve_drop_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/drop_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/drop_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_drop_std_value(graph, values, name, suffix)
  local variance = curve_drop_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance, name .. "/drop_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_drop_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_mean_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropMeanLoss = Losses.curve_drop_mean_loss

function Losses.curve_drop_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_max_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropMaxLoss = Losses.curve_drop_max_loss

function Losses.curve_drop_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_min_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropMinLoss = Losses.curve_drop_min_loss

function Losses.curve_drop_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_drop_variance_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_drop_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_drop_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropVarianceLoss = Losses.curve_drop_variance_loss

function Losses.curve_drop_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_std_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_drop_std_value(graph, targets, name, "target")
  local prediction_std = curve_drop_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropStdLoss = Losses.curve_drop_std_loss

local function curve_drop_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/drop_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/drop_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_drop_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/drop_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/drop_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_drop_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/drop_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/drop_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/drop_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/drop_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/drop_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/drop_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/drop_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_drop_range_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_range_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropRangeLoss = Losses.curve_drop_range_loss

function Losses.curve_drop_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_drop_energy_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_drop_energy_value(graph, targets, name, "target")
  local prediction_energy = curve_drop_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropEnergyLoss = Losses.curve_drop_energy_loss

function Losses.curve_drop_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_mad_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_drop_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_drop_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropMADLoss = Losses.curve_drop_mad_loss

function Losses.curve_drop_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_drop_cv_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_drop_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_drop_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropCVLoss = Losses.curve_drop_cv_loss

function Losses.curve_drop_absolute_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_drop_absolute_mean_loss"
  local targets = curve_drop_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_drop_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveDropAbsoluteMeanLoss =
  Losses.curve_drop_absolute_mean_loss

function Losses.curve_drop_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_l1_regularization_loss"
  local values = curve_drop_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/drop_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveDropL1RegularizationLoss = Losses.curve_drop_l1_regularization_loss

function Losses.curve_drop_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_l2_regularization_loss"
  local values = curve_drop_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/drop_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveDropL2RegularizationLoss = Losses.curve_drop_l2_regularization_loss

function Losses.curve_drop_euclidean_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_euclidean_regularization_loss"
  local values = curve_drop_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/drop_reg_euclidean_squared", "float32"), { 0 },
    name .. "/drop_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveDropEuclideanRegularizationLoss =
  Losses.curve_drop_euclidean_regularization_loss

function Losses.curve_drop_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_max_regularization_loss"
  local values = curve_drop_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/drop_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveDropMaxRegularizationLoss =
  Losses.curve_drop_max_regularization_loss

function Losses.curve_drop_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_range_regularization_loss"
  local values = curve_drop_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/drop_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/drop_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveDropRangeRegularizationLoss =
  Losses.curve_drop_range_regularization_loss

local function curve_lock_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 9 then
    error(name .. " requires options.length >= 9", 3)
  end
  local drops = curve_drop_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 9 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/lock_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/lock_next_indices", "int32")
  local previous = tf.gather(graph, drops, previous_index, 0,
    name .. "/lock_previous_drop", "float32", "int32")
  local following = tf.gather(graph, drops, next_index, 0,
    name .. "/lock_next_drop", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/locks", "float32")
end

local function curve_lock_variance_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_stat_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_stat_" .. suffix .. "_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/lock_stat_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/lock_stat_" .. suffix .. "_variance", "float32", false)
end

local function curve_lock_std_value(graph, values, name, suffix)
  local variance = curve_lock_variance_value(graph, values, name, suffix)
  return tf.sqrt(graph, variance, name .. "/lock_stat_" .. suffix .. "_std",
    "float32")
end

function Losses.curve_lock_mean_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_mean_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mean = tf.reduce_mean(graph, targets, { 0 },
    name .. "/target_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockMeanLoss = Losses.curve_lock_mean_loss

function Losses.curve_lock_max_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_max_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_max = tf.reduce_max(graph, targets, { 0 }, name .. "/target_max",
    "float32", false)
  local prediction_max = tf.reduce_max(graph, predictions, { 0 },
    name .. "/prediction_max", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_max, target_max,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockMaxLoss = Losses.curve_lock_max_loss

function Losses.curve_lock_min_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_min_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_min = tf.reduce_min(graph, targets, { 0 }, name .. "/target_min",
    "float32", false)
  local prediction_min = tf.reduce_min(graph, predictions, { 0 },
    name .. "/prediction_min", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_min, target_min,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockMinLoss = Losses.curve_lock_min_loss

function Losses.curve_lock_variance_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_lock_variance_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_variance = curve_lock_variance_value(graph, targets, name,
    "target")
  local prediction_variance = curve_lock_variance_value(graph, predictions,
    name, "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_variance, target_variance,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockVarianceLoss = Losses.curve_lock_variance_loss

function Losses.curve_lock_std_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_std_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_std = curve_lock_std_value(graph, targets, name, "target")
  local prediction_std = curve_lock_std_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_std, target_std,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockStdLoss = Losses.curve_lock_std_loss

local function curve_lock_energy_value(graph, values, name, suffix)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/lock_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/lock_metric_" .. suffix .. "_energy", "float32", false)
end

local function curve_lock_mad_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_metric_" .. suffix .. "_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/lock_metric_" .. suffix .. "_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 },
    name .. "/lock_metric_" .. suffix .. "_mad", "float32", false)
end

local function curve_lock_cv_value(graph, values, name, suffix)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_metric_" .. suffix .. "_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_metric_" .. suffix .. "_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/lock_metric_" .. suffix .. "_squared", "float32"), { 0 },
    name .. "/lock_metric_" .. suffix .. "_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/lock_metric_" .. suffix .. "_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/lock_metric_" .. suffix .. "_absolute_mean", "float32"),
    tf.constant(graph, 1e-12,
      name .. "/lock_metric_" .. suffix .. "_epsilon", "float32"),
    name .. "/lock_metric_" .. suffix .. "_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator,
    name .. "/lock_metric_" .. suffix .. "_cv", "float32")
end

function Losses.curve_lock_range_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_range_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_range = tf.sub(graph, tf.reduce_max(graph, targets, { 0 },
    name .. "/target_maximum", "float32", false), tf.reduce_min(graph,
    targets, { 0 }, name .. "/target_minimum", "float32", false),
    name .. "/target_range", "float32")
  local prediction_range = tf.sub(graph, tf.reduce_max(graph, predictions,
    { 0 }, name .. "/prediction_maximum", "float32", false),
    tf.reduce_min(graph, predictions, { 0 },
      name .. "/prediction_minimum", "float32", false),
    name .. "/prediction_range", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_range, target_range,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockRangeLoss = Losses.curve_lock_range_loss

function Losses.curve_lock_energy_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_lock_energy_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_energy = curve_lock_energy_value(graph, targets, name, "target")
  local prediction_energy = curve_lock_energy_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_energy, target_energy,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockEnergyLoss = Losses.curve_lock_energy_loss

function Losses.curve_lock_mad_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_mad_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_mad = curve_lock_mad_value(graph, targets, name, "target")
  local prediction_mad = curve_lock_mad_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_mad, target_mad,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockMADLoss = Losses.curve_lock_mad_loss

function Losses.curve_lock_cv_loss(graph, x, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_lock_cv_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_cv = curve_lock_cv_value(graph, targets, name, "target")
  local prediction_cv = curve_lock_cv_value(graph, predictions, name,
    "prediction")
  return tf.abs(graph, tf.sub(graph, prediction_cv, target_cv,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockCVLoss = Losses.curve_lock_cv_loss

function Losses.curve_lock_absolute_mean_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_lock_absolute_mean_loss"
  local targets = curve_lock_values(graph, x, y_true, options, name .. "/target")
  local predictions = curve_lock_values(graph, x, y_prediction, options,
    name .. "/prediction")
  local target_absolute = tf.abs(graph, targets,
    name .. "/target_absolute", "float32")
  local prediction_absolute = tf.abs(graph, predictions,
    name .. "/prediction_absolute", "float32")
  local target_mean = tf.reduce_mean(graph, target_absolute, { 0 },
    name .. "/target_absolute_mean", "float32", false)
  local prediction_mean = tf.reduce_mean(graph, prediction_absolute, { 0 },
    name .. "/prediction_absolute_mean", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_mean, target_mean,
    name .. "/difference", "float32"), name, "float32")
end

Losses.CurveLockAbsoluteMeanLoss =
  Losses.curve_lock_absolute_mean_loss

function Losses.curve_lock_l1_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_l1_regularization_loss"
  local values = curve_lock_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.abs(graph, values,
    name .. "/lock_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveLockL1RegularizationLoss = Losses.curve_lock_l1_regularization_loss

function Losses.curve_lock_l2_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_l2_regularization_loss"
  local values = curve_lock_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/lock_reg_squared", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveLockL2RegularizationLoss = Losses.curve_lock_l2_regularization_loss

function Losses.curve_lock_euclidean_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_euclidean_regularization_loss"
  local values = curve_lock_values(graph, x, y, options, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/lock_reg_euclidean_squared", "float32"), { 0 },
    name .. "/lock_reg_squared_sum", "float32", false), name, "float32")
end

Losses.CurveLockEuclideanRegularizationLoss =
  Losses.curve_lock_euclidean_regularization_loss

function Losses.curve_lock_max_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_max_regularization_loss"
  local values = curve_lock_values(graph, x, y, options, name)
  return tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/lock_reg_absolute", "float32"), { 0 }, name, "float32", false)
end

Losses.CurveLockMaxRegularizationLoss =
  Losses.curve_lock_max_regularization_loss

function Losses.curve_lock_range_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_range_regularization_loss"
  local values = curve_lock_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/lock_reg_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/lock_reg_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Losses.CurveLockRangeRegularizationLoss =
  Losses.curve_lock_range_regularization_loss

local function curve_geometry_metric_values(graph, x, y, options, name)
  local x_previous, x_next, y_previous, y_next, x_values, y_values =
    curve_polygon_loss_values(graph, x, y, options, name .. "/polygon")
  local polygon = {
    x_previous = x_previous,
    x_next = x_next,
    y_previous = y_previous,
    y_next = y_next,
    x = x_values,
    y = y_values,
  }
  local signed = curve_polygon_signed_area_value(graph, polygon, name, "signed")
  local absolute_area = tf.abs(graph, signed, name .. "/absolute_area",
    "float32")
  local x_extent = tf.sub(graph, tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false), tf.reduce_min(graph, x_values,
    { 0 }, name .. "/x_minimum", "float32", false),
    name .. "/x_extent", "float32")
  local y_extent = tf.sub(graph, tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false), tf.reduce_min(graph, y_values,
    { 0 }, name .. "/y_minimum", "float32", false),
    name .. "/y_extent", "float32")
  local bbox_area = tf.mul(graph, x_extent, y_extent, name .. "/bbox_area",
    "float32")
  local bbox_perimeter = tf.mul(graph, tf.add(graph, x_extent, y_extent,
    name .. "/extent_sum", "float32"), tf.constant(graph, 2,
    name .. "/two", "float32"), name .. "/bbox_perimeter", "float32")
  local diagonal = tf.sqrt(graph, tf.add(graph, tf.square(graph, x_extent,
    name .. "/x_squared", "float32"), tf.square(graph, y_extent,
    name .. "/y_squared", "float32"), name .. "/extent_squared_sum",
    "float32"), name .. "/bbox_diagonal", "float32")
  local first_index = tf.constant(graph, { 0 }, name .. "/first_index",
    "int32")
  local last_index = tf.constant(graph, { options.length - 1 },
    name .. "/last_index", "int32")
  local x_first = tf.gather(graph, x_values, first_index, 0,
    name .. "/x_first", "float32", "int32")
  local x_last = tf.gather(graph, x_values, last_index, 0,
    name .. "/x_last", "float32", "int32")
  local y_first = tf.gather(graph, y_values, first_index, 0,
    name .. "/y_first", "float32", "int32")
  local y_last = tf.gather(graph, y_values, last_index, 0,
    name .. "/y_last", "float32", "int32")
  local chord_x = tf.sub(graph, x_last, x_first, name .. "/chord_x",
    "float32")
  local chord_y = tf.sub(graph, y_last, y_first, name .. "/chord_y",
    "float32")
  local chord = tf.reduce_sum(graph, tf.sqrt(graph, tf.add(graph,
    tf.square(graph, chord_x, name .. "/chord_x_squared", "float32"),
    tf.square(graph, chord_y, name .. "/chord_y_squared", "float32"),
    name .. "/chord_squared_sum", "float32"), name .. "/chord", "float32"),
    { 0 }, name .. "/chord_length", "float32", false)
  local segment_lengths = curve_segment_length_values(graph, x, y, options,
    name .. "/segments")
  local curve_length = tf.reduce_sum(graph, segment_lengths, { 0 },
    name .. "/curve_length", "float32", false)
  local epsilon = tf.constant(graph, 1e-12, name .. "/epsilon", "float32")
  local safe_bbox = tf.maximum(graph, bbox_area, epsilon,
    name .. "/safe_bbox", "float32")
  local safe_perimeter = tf.maximum(graph, bbox_perimeter, epsilon,
    name .. "/safe_perimeter", "float32")
  local safe_diagonal = tf.maximum(graph, diagonal, epsilon,
    name .. "/safe_diagonal", "float32")
  return {
    absolute_area = absolute_area,
    bbox_fill_ratio = tf.div(graph, absolute_area, safe_bbox,
      name .. "/bbox_fill_ratio", "float32"),
    chord_diagonal_ratio = tf.div(graph, chord, safe_diagonal,
      name .. "/chord_diagonal_ratio", "float32"),
    length_perimeter_ratio = tf.div(graph, curve_length, safe_perimeter,
      name .. "/length_perimeter_ratio", "float32"),
    length_diagonal_ratio = tf.div(graph, curve_length, safe_diagonal,
      name .. "/length_diagonal_ratio", "float32"),
  }
end

local function curve_geometry_difference(graph, x, y_true, y_prediction,
    options, name, key)
  local targets = curve_geometry_metric_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_geometry_metric_values(graph, x, y_prediction,
    options, name .. "/prediction")
  return tf.abs(graph, tf.sub(graph, predictions[key], targets[key],
    name .. "/difference", "float32"), name, "float32")
end

function Losses.curve_absolute_area_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_absolute_area_loss"
  return curve_geometry_difference(graph, x, y_true, y_prediction, options,
    name, "absolute_area")
end

Losses.CurveAbsoluteAreaLoss = Losses.curve_absolute_area_loss

function Losses.curve_bbox_fill_ratio_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_fill_ratio_loss"
  return curve_geometry_difference(graph, x, y_true, y_prediction, options,
    name, "bbox_fill_ratio")
end

Losses.CurveBBoxFillRatioLoss = Losses.curve_bbox_fill_ratio_loss

function Losses.curve_chord_diagonal_ratio_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_chord_diagonal_ratio_loss"
  return curve_geometry_difference(graph, x, y_true, y_prediction, options,
    name, "chord_diagonal_ratio")
end

Losses.CurveChordDiagonalRatioLoss = Losses.curve_chord_diagonal_ratio_loss

function Losses.curve_length_perimeter_ratio_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_length_perimeter_ratio_loss"
  return curve_geometry_difference(graph, x, y_true, y_prediction, options,
    name, "length_perimeter_ratio")
end

Losses.CurveLengthPerimeterRatioLoss =
  Losses.curve_length_perimeter_ratio_loss

function Losses.curve_length_diagonal_ratio_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_length_diagonal_ratio_loss"
  return curve_geometry_difference(graph, x, y_true, y_prediction, options,
    name, "length_diagonal_ratio")
end

Losses.CurveLengthDiagonalRatioLoss =
  Losses.curve_length_diagonal_ratio_loss

local function curve_geometry_regularization(graph, x, y, options, name, key)
  local values = curve_geometry_metric_values(graph, x, y, options, name)
  return tf.abs(graph, values[key], name, "float32")
end

function Losses.curve_absolute_area_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_absolute_area_regularization_loss"
  return curve_geometry_regularization(graph, x, y, options, name,
    "absolute_area")
end

Losses.CurveAbsoluteAreaRegularizationLoss =
  Losses.curve_absolute_area_regularization_loss

function Losses.curve_bbox_fill_ratio_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_fill_ratio_regularization_loss"
  return curve_geometry_regularization(graph, x, y, options, name,
    "bbox_fill_ratio")
end

Losses.CurveBBoxFillRatioRegularizationLoss =
  Losses.curve_bbox_fill_ratio_regularization_loss

function Losses.curve_chord_diagonal_ratio_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_chord_diagonal_ratio_regularization_loss"
  return curve_geometry_regularization(graph, x, y, options, name,
    "chord_diagonal_ratio")
end

Losses.CurveChordDiagonalRatioRegularizationLoss =
  Losses.curve_chord_diagonal_ratio_regularization_loss

function Losses.curve_length_perimeter_ratio_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_length_perimeter_ratio_regularization_loss"
  return curve_geometry_regularization(graph, x, y, options, name,
    "length_perimeter_ratio")
end

Losses.CurveLengthPerimeterRatioRegularizationLoss =
  Losses.curve_length_perimeter_ratio_regularization_loss

function Losses.curve_length_diagonal_ratio_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or
    "curve_length_diagonal_ratio_regularization_loss"
  return curve_geometry_regularization(graph, x, y, options, name,
    "length_diagonal_ratio")
end

Losses.CurveLengthDiagonalRatioRegularizationLoss =
  Losses.curve_length_diagonal_ratio_regularization_loss

local function curve_bbox_metric_values(graph, x, y, options, name)
  local _, _, _, _, x_values, y_values = curve_polygon_loss_values(graph, x,
    y, options, name .. "/polygon")
  local x_minimum = tf.reduce_min(graph, x_values, { 0 },
    name .. "/x_minimum", "float32", false)
  local x_maximum = tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false)
  local y_minimum = tf.reduce_min(graph, y_values, { 0 },
    name .. "/y_minimum", "float32", false)
  local y_maximum = tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false)
  local half = tf.constant(graph, 0.5, name .. "/half", "float32")
  local center_x = tf.mul(graph, tf.add(graph, x_minimum, x_maximum,
    name .. "/x_center_sum", "float32"), half, name .. "/center_x", "float32")
  local center_y = tf.mul(graph, tf.add(graph, y_minimum, y_maximum,
    name .. "/y_center_sum", "float32"), half, name .. "/center_y", "float32")
  local center_norm = tf.sqrt(graph, tf.add(graph, tf.square(graph, center_x,
    name .. "/center_x_squared", "float32"), tf.square(graph, center_y,
    name .. "/center_y_squared", "float32"), name .. "/center_squared_sum",
    "float32"), name .. "/center_norm", "float32")
  local centroid_x = tf.reduce_mean(graph, x_values, { 0 },
    name .. "/centroid_x", "float32", false)
  local centroid_y = tf.reduce_mean(graph, y_values, { 0 },
    name .. "/centroid_y", "float32", false)
  local centroid_x_from_center = tf.sub(graph, centroid_x, center_x,
    name .. "/centroid_x_difference", "float32")
  local centroid_y_from_center = tf.sub(graph, centroid_y, center_y,
    name .. "/centroid_y_difference", "float32")
  local centroid_bbox_center_distance = tf.sqrt(graph, tf.add(graph,
    tf.square(graph, centroid_x_from_center,
      name .. "/centroid_x_squared", "float32"), tf.square(graph,
      centroid_y_from_center, name .. "/centroid_y_squared", "float32"),
    name .. "/centroid_squared_sum", "float32"),
    name .. "/centroid_bbox_center_distance", "float32")
  local x_extent = tf.sub(graph, x_maximum, x_minimum,
    name .. "/x_extent", "float32")
  local y_extent = tf.sub(graph, y_maximum, y_minimum,
    name .. "/y_extent", "float32")
  local maximum = tf.maximum(graph, x_extent, y_extent, name .. "/maximum",
    "float32")
  local minimum = tf.minimum(graph, x_extent, y_extent, name .. "/minimum",
    "float32")
  local epsilon = tf.constant(graph, 1e-12, name .. "/epsilon", "float32")
  maximum = tf.maximum(graph, maximum, epsilon, name .. "/safe_maximum",
    "float32")
  local safe_minimum = tf.maximum(graph, minimum, epsilon,
    name .. "/safe_minimum", "float32")
  local aspect_ratio = tf.div(graph, maximum, safe_minimum,
    name .. "/aspect_ratio", "float32")
  local ratio = tf.div(graph, minimum, maximum, name .. "/ratio", "float32")
  local complement = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, ratio, name .. "/ratio_squared", "float32"),
    name .. "/complement", "float32")
  complement = tf.maximum(graph, complement, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/safe_complement", "float32")
  local eccentricity = tf.sqrt(graph, complement, name .. "/eccentricity",
    "float32")
  return {
    center_x = center_x,
    center_y = center_y,
    center_norm = center_norm,
    centroid_bbox_center_distance = centroid_bbox_center_distance,
    eccentricity = eccentricity,
    aspect_ratio = aspect_ratio,
  }
end

local function curve_bbox_metric_difference(graph, x, y_true, y_prediction,
    options, name, key)
  local targets = curve_bbox_metric_values(graph, x, y_true, options,
    name .. "/target")
  local predictions = curve_bbox_metric_values(graph, x, y_prediction, options,
    name .. "/prediction")
  return tf.abs(graph, tf.sub(graph, predictions[key], targets[key],
    name .. "/difference", "float32"), name, "float32")
end

function Losses.curve_bbox_center_x_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_center_x_loss"
  return curve_bbox_metric_difference(graph, x, y_true, y_prediction, options,
    name, "center_x")
end

Losses.CurveBBoxCenterXLoss = Losses.curve_bbox_center_x_loss

function Losses.curve_bbox_center_norm_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_center_norm_loss"
  return curve_bbox_metric_difference(graph, x, y_true, y_prediction, options,
    name, "center_norm")
end

Losses.CurveBBoxCenterNormLoss = Losses.curve_bbox_center_norm_loss

function Losses.curve_centroid_bbox_center_distance_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_centroid_bbox_center_distance_loss"
  return curve_bbox_metric_difference(graph, x, y_true, y_prediction, options,
    name, "centroid_bbox_center_distance")
end

Losses.CurveCentroidBBoxCenterDistanceLoss =
  Losses.curve_centroid_bbox_center_distance_loss

function Losses.curve_bbox_eccentricity_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_eccentricity_loss"
  return curve_bbox_metric_difference(graph, x, y_true, y_prediction, options,
    name, "eccentricity")
end

Losses.CurveBBoxEccentricityLoss = Losses.curve_bbox_eccentricity_loss

function Losses.curve_bbox_center_x_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_center_x_regularization_loss"
  local values = curve_bbox_metric_values(graph, x, y, options, name)
  return tf.abs(graph, values.center_x, name, "float32")
end

Losses.CurveBBoxCenterXRegularizationLoss =
  Losses.curve_bbox_center_x_regularization_loss

local function curve_bbox_regularization(graph, x, y, options, name, key)
  local values = curve_bbox_metric_values(graph, x, y, options, name)
  return tf.abs(graph, values[key], name, "float32")
end

function Losses.curve_bbox_center_y_regularization_loss(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_center_y_regularization_loss"
  return curve_bbox_regularization(graph, x, y, options, name, "center_y")
end

Losses.CurveBBoxCenterYRegularizationLoss =
  Losses.curve_bbox_center_y_regularization_loss

function Losses.curve_bbox_center_norm_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_center_norm_regularization_loss"
  return curve_bbox_regularization(graph, x, y, options, name, "center_norm")
end

Losses.CurveBBoxCenterNormRegularizationLoss =
  Losses.curve_bbox_center_norm_regularization_loss

function Losses.curve_centroid_bbox_center_distance_regularization_loss(graph,
    x, y, options)
  options = options or {}
  local name = options.name or
    "curve_centroid_bbox_center_distance_regularization_loss"
  return curve_bbox_regularization(graph, x, y, options, name,
    "centroid_bbox_center_distance")
end

Losses.CurveCentroidBBoxCenterDistanceRegularizationLoss =
  Losses.curve_centroid_bbox_center_distance_regularization_loss

function Losses.curve_bbox_eccentricity_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_eccentricity_regularization_loss"
  return curve_bbox_regularization(graph, x, y, options, name, "eccentricity")
end

Losses.CurveBBoxEccentricityRegularizationLoss =
  Losses.curve_bbox_eccentricity_regularization_loss

function Losses.curve_bbox_aspect_ratio_regularization_loss(graph, x, y,
    options)
  options = options or {}
  local name = options.name or "curve_bbox_aspect_ratio_regularization_loss"
  return curve_bbox_regularization(graph, x, y, options, name, "aspect_ratio")
end

Losses.CurveBBoxAspectRatioRegularizationLoss =
  Losses.curve_bbox_aspect_ratio_regularization_loss

local function curve_skewness_loss_value(graph, values, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/skew_mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/skew_difference", "float32")
  local squared = tf.square(graph, difference, name .. "/skew_squared",
    "float32")
  local cubed = tf.mul(graph, difference, squared, name .. "/skew_cubed",
    "float32")
  local variance = tf.reduce_mean(graph, squared, { 0 },
    name .. "/skew_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance, name .. "/skew_std",
    "float32")
  local cubed_std = tf.pow(graph, standard_deviation, tf.constant(graph, 3,
    name .. "/skew_three", "float32"), name .. "/skew_std_cubed", "float32")
  local denominator = tf.add(graph, cubed_std, tf.constant(graph, 1e-12,
    name .. "/skew_epsilon", "float32"), name .. "/skew_denominator",
    "float32")
  local third_moment = tf.reduce_mean(graph, cubed, { 0 },
    name .. "/skew_third_moment", "float32", false)
  return tf.div(graph, third_moment, denominator, name .. "/skewness",
    "float32")
end

local function curve_kurtosis_loss_value(graph, values, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/kurt_mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/kurt_difference", "float32")
  local squared = tf.square(graph, difference, name .. "/kurt_squared",
    "float32")
  local fourth = tf.square(graph, squared, name .. "/kurt_fourth", "float32")
  local variance = tf.reduce_mean(graph, squared, { 0 },
    name .. "/kurt_variance", "float32", false)
  local fourth_moment = tf.reduce_mean(graph, fourth, { 0 },
    name .. "/kurt_fourth_moment", "float32", false)
  local denominator = tf.add(graph, tf.square(graph, variance,
    name .. "/kurt_variance_squared", "float32"), tf.constant(graph, 1e-12,
    name .. "/kurt_epsilon", "float32"), name .. "/kurt_denominator",
    "float32")
  local ratio = tf.div(graph, fourth_moment, denominator,
    name .. "/kurt_ratio", "float32")
  return tf.sub(graph, ratio, tf.constant(graph, 3, name .. "/kurt_three",
    "float32"), name .. "/kurtosis", "float32")
end

local function curve_shape_difference(graph, target_values, prediction_values,
    name, metric)
  local moment = metric == "skewness" and curve_skewness_loss_value or
    curve_kurtosis_loss_value
  local target = moment(graph, target_values, name .. "/target")
  local prediction = moment(graph, prediction_values, name .. "/prediction")
  return tf.abs(graph, tf.sub(graph, prediction, target,
    name .. "/difference", "float32"), name, "float32")
end

function Losses.curve_slope_skewness_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_skewness_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  return curve_shape_difference(graph, targets, predictions, name, "skewness")
end

Losses.CurveSlopeSkewnessLoss = Losses.curve_slope_skewness_loss

function Losses.curve_slope_kurtosis_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_slope_kurtosis_loss"
  local targets, predictions = curve_slope_loss_values(graph, x, y_true,
    y_prediction, options, name)
  return curve_shape_difference(graph, targets, predictions, name, "kurtosis")
end

Losses.CurveSlopeKurtosisLoss = Losses.curve_slope_kurtosis_loss

function Losses.curve_speed_skewness_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_skewness_loss"
  local targets = curve_speed_values(graph, x, y_true, options,
    name .. "/target_speed")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction_speed")
  return curve_shape_difference(graph, targets, predictions, name, "skewness")
end

Losses.CurveSpeedSkewnessLoss = Losses.curve_speed_skewness_loss

function Losses.curve_speed_kurtosis_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_speed_kurtosis_loss"
  local targets = curve_speed_values(graph, x, y_true, options,
    name .. "/target_speed")
  local predictions = curve_speed_values(graph, x, y_prediction, options,
    name .. "/prediction_speed")
  return curve_shape_difference(graph, targets, predictions, name, "kurtosis")
end

Losses.CurveSpeedKurtosisLoss = Losses.curve_speed_kurtosis_loss

function Losses.curve_curvature_skewness_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_skewness_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  targets = tf.abs(graph, targets, name .. "/target_curvature_abs", "float32")
  predictions = tf.abs(graph, predictions,
    name .. "/prediction_curvature_abs", "float32")
  return curve_shape_difference(graph, targets, predictions, name, "skewness")
end

Losses.CurveCurvatureSkewnessLoss = Losses.curve_curvature_skewness_loss

function Losses.curve_curvature_kurtosis_loss(graph, x, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_curvature_kurtosis_loss"
  local targets, predictions = curve_curvature_loss_values(graph, x, y_true,
    y_prediction, options, name)
  targets = tf.abs(graph, targets, name .. "/target_curvature_abs", "float32")
  predictions = tf.abs(graph, predictions,
    name .. "/prediction_curvature_abs", "float32")
  return curve_shape_difference(graph, targets, predictions, name, "kurtosis")
end

Losses.CurveCurvatureKurtosisLoss = Losses.curve_curvature_kurtosis_loss

function Losses.curve_segment_length_skewness_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_skewness_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target_segments")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction_segments")
  return curve_shape_difference(graph, targets, predictions, name, "skewness")
end

Losses.CurveSegmentLengthSkewnessLoss =
  Losses.curve_segment_length_skewness_loss

function Losses.curve_segment_length_kurtosis_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_segment_length_kurtosis_loss"
  local targets = curve_segment_length_values(graph, x, y_true, options,
    name .. "/target_segments")
  local predictions = curve_segment_length_values(graph, x, y_prediction,
    options, name .. "/prediction_segments")
  return curve_shape_difference(graph, targets, predictions, name, "kurtosis")
end

Losses.CurveSegmentLengthKurtosisLoss =
  Losses.curve_segment_length_kurtosis_loss

function Losses.curve_turning_angle_skewness_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_skewness_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target_angles")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction_angles")
  return curve_shape_difference(graph, targets, predictions, name, "skewness")
end

Losses.CurveTurningAngleSkewnessLoss =
  Losses.curve_turning_angle_skewness_loss

function Losses.curve_turning_angle_kurtosis_loss(graph, x, y_true,
    y_prediction, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_kurtosis_loss"
  local targets = curve_turning_angle_values(graph, x, y_true, options,
    name .. "/target_angles")
  local predictions = curve_turning_angle_values(graph, x, y_prediction,
    options, name .. "/prediction_angles")
  return curve_shape_difference(graph, targets, predictions, name, "kurtosis")
end

Losses.CurveTurningAngleKurtosisLoss =
  Losses.curve_turning_angle_kurtosis_loss

return Losses
