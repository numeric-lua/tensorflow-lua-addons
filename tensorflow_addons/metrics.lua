local tf = require("tensorflow")
local Ops = require("tensorflow_addons.ops")
local Losses = require("tensorflow_addons.losses")
local Image = require("tensorflow_addons.image")

local Metrics = {}

local function binary_predictions(graph, predictions, labels, options, name)
  local dtype = options.dtype or "float32"
  local threshold = options.threshold or 0.5
  labels = tf.cast(graph, labels, labels.dtype or "float32", dtype,
    name .. "/labels")
  local threshold_op = tf.constant(graph, threshold, name .. "/threshold", dtype)
  local predicted = Ops.greater(graph, predictions, threshold_op,
    name .. "/greater", dtype)
  return tf.cast(graph, predicted, "bool", dtype, name .. "/predicted"), labels
end

local function binary_counts(graph, predictions, labels, threshold, name)
  local predicted, labels_float = binary_predictions(graph, predictions, labels,
    { threshold = threshold }, name)
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local tp = Ops.sum_all(graph, tf.mul(graph, predicted, labels_float,
    name .. "/tp_tensor", "float32"), name .. "/tp", "float32")
  local fp = Ops.sum_all(graph, tf.mul(graph, predicted,
    tf.sub(graph, one, labels_float, name .. "/one_minus_labels", "float32"),
    name .. "/fp_tensor", "float32"), name .. "/fp", "float32")
  local fn = Ops.sum_all(graph, tf.mul(graph,
    tf.sub(graph, one, predicted, name .. "/one_minus_predicted", "float32"),
    labels_float, name .. "/fn_tensor", "float32"), name .. "/fn", "float32")
  local tn = Ops.sum_all(graph, tf.mul(graph,
    tf.sub(graph, one, predicted, name .. "/one_minus_predicted_tn", "float32"),
    tf.sub(graph, one, labels_float, name .. "/one_minus_labels_tn", "float32"),
    name .. "/tn_tensor", "float32"), name .. "/tn", "float32")
  return tp, fp, fn, tn
end

local function class_id_counts(graph, predictions, labels, options, name)
  local class_id = options.class_id
  if type(class_id) ~= "number" or class_id % 1 ~= 0 or class_id < 0 then
    error(name .. " class_id must be a non-negative integer", 4)
  end
  local dtype = options.dtype or "float32"
  local index = tf.constant(graph, class_id, name .. "/class_id", "int32")
  local prediction_class = tf.gather(graph, predictions, index, -1,
    name .. "/prediction_class", predictions.dtype or dtype)
  local label_class = tf.gather(graph, labels, index, -1,
    name .. "/label_class", labels.dtype or dtype)
  return binary_counts(graph, prediction_class, label_class,
    options.threshold or 0.5, name)
end

local function finite_number(value)
  return type(value) == "number" and value == value and value ~= math.huge and
    value ~= -math.huge
end

local function validate_threshold_count(value, name)
  if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
    error(name .. " num_thresholds must be a positive integer", 4)
  end
  return value
end

-- Keras-style thresholds for the sensitivity/specificity metrics: a linearly
-- spaced set in [0, 1] with both endpoints.  A single threshold is 0.5.
local function sensitivity_thresholds(count, name)
  count = validate_threshold_count(count or 200, name)
  if count == 1 then return { 0.5 } end
  local values = { 0 }
  for index = 1, count - 2 do
    values[#values + 1] = index / (count - 1)
  end
  values[#values + 1] = 1
  return values
end

-- AUC thresholds follow Keras: the interior thresholds are evenly spaced in
-- (0, 1), and endpoints slightly outside [0, 1] handle exact 0 and 1 scores.
local function auc_thresholds(options, name)
  local epsilon = 1e-7
  local supplied = options.thresholds
  if supplied ~= nil then
    if type(supplied) ~= "table" or #supplied == 0 then
      error(name .. " thresholds must be a non-empty list", 4)
    end
    local values = {}
    for index, value in ipairs(supplied) do
      if not finite_number(value) or value < 0 or value > 1 then
        error(name .. " thresholds must be numbers in [0, 1]", 4)
      end
      values[index] = value
    end
    table.sort(values)
    local result = { -epsilon }
    for _, value in ipairs(values) do result[#result + 1] = value end
    result[#result + 1] = 1 + epsilon
    return result, #result
  end
  local count = validate_threshold_count(options.num_thresholds or 200, name)
  if count <= 1 then
    error(name .. " num_thresholds must be greater than 1", 4)
  end
  local values = { -epsilon }
  for index = 1, count - 2 do
    values[#values + 1] = index / (count - 1)
  end
  values[#values + 1] = 1 + epsilon
  return values, count
end

local function vector_slice(graph, input, start, length, name, dtype)
  return tf.slice(graph, input, { start }, { length }, name, dtype)
end

-- Count TP/FP/FN/TN at every threshold.  Labels and predictions are flattened,
-- matching Keras' default binary (non-multi-label) treatment.
local function thresholded_counts(graph, predictions, labels, thresholds,
    from_logits, name, dtype)
  labels = tf.cast(graph, labels, labels.dtype or dtype, dtype,
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  if from_logits then
    predictions = tf.nn.sigmoid(graph, predictions, name .. "/sigmoid", dtype)
  end
  local flat_labels = Ops.flatten(graph, labels, name .. "/labels_flat", dtype)
  local flat_predictions = Ops.flatten(graph, predictions,
    name .. "/predictions_flat", dtype)
  local threshold_op = tf.constant(graph, thresholds, name .. "/thresholds",
    dtype)
  local threshold_matrix = tf.expand_dims(graph, threshold_op, 1,
    name .. "/threshold_matrix", dtype)
  local prediction_matrix = tf.expand_dims(graph, flat_predictions, 0,
    name .. "/prediction_matrix", dtype)
  local positive = Ops.greater(graph, prediction_matrix, threshold_matrix,
    name .. "/positive", dtype)
  local positive_float = tf.cast(graph, positive, "bool", dtype,
    name .. "/positive_float")
  local label_matrix = tf.expand_dims(graph, flat_labels, 0,
    name .. "/label_matrix", dtype)
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  local label_negative = tf.sub(graph, one, label_matrix,
    name .. "/label_negative", dtype)
  local prediction_negative = tf.sub(graph, one, positive_float,
    name .. "/prediction_negative", dtype)
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, positive_float,
    label_matrix, name .. "/tp_tensor", dtype), { 1 }, name .. "/tp", dtype,
    false)
  local false_positive = tf.reduce_sum(graph, tf.mul(graph, positive_float,
    label_negative, name .. "/fp_tensor", dtype), { 1 }, name .. "/fp", dtype,
    false)
  local false_negative = tf.reduce_sum(graph, tf.mul(graph, prediction_negative,
    label_matrix, name .. "/fn_tensor", dtype), { 1 }, name .. "/fn", dtype,
    false)
  local true_negative = tf.reduce_sum(graph, tf.mul(graph, prediction_negative,
    label_negative, name .. "/tn_tensor", dtype), { 1 }, name .. "/tn", dtype,
    false)
  return true_positive, false_positive, false_negative, true_negative
end

local function true_positive_rate(graph, true_positive, false_negative, name,
    dtype)
  return Ops.clean_div(graph, true_positive, tf.add(graph, true_positive,
    false_negative, name .. "/actual_positive", dtype), name, dtype)
end

local function max_under_constraint(graph, constrained, dependent, target, name,
    dtype)
  local feasible = tf.greater_equal(graph, constrained,
    tf.constant(graph, target, name .. "/target", dtype),
    name .. "/feasible", dtype)
  local feasible_float = tf.cast(graph, feasible, "bool", dtype,
    name .. "/feasible_float")
  local masked = tf.mul(graph, dependent, feasible_float,
    name .. "/masked", dtype)
  local maximum = tf.reduce_max(graph, masked, { 0 }, name .. "/maximum", dtype,
    false)
  return Ops.maximum(graph, maximum, tf.constant(graph, 0, name .. "/zero",
    dtype), name, dtype)
end

local integer_dtypes = {
  int8 = true,
  int16 = true,
  int32 = true,
  int64 = true,
  uint8 = true,
  uint16 = true,
  uint32 = true,
  uint64 = true,
}

local function tensor_dtype(tensor, fallback)
  return (type(tensor) == "table" and tensor.dtype) or fallback or "float32"
end

local function is_integer_dtype(dtype)
  return integer_dtypes[dtype] == true
end

local function cast_to_int64(graph, tensor, name)
  local dtype = tensor_dtype(tensor)
  if dtype == "int64" then return tensor end
  return tf.cast(graph, tensor, dtype, "int64", name)
end

-- Convert labels or predictions to integer class ids.  Integer tensors are
-- already class ids; floating point tensors are one-hot rows or score vectors.
local function tensor_classes(graph, tensor, options, one_hot_option, name)
  local dtype = tensor_dtype(tensor, options.dtype)
  local one_hot = options[one_hot_option]
  if one_hot == nil then one_hot = not is_integer_dtype(dtype) end
  if one_hot then
    return tf.argmax(graph, tensor, -1, name .. "/argmax", dtype, "int64"),
      true
  end
  return cast_to_int64(graph, tensor, name .. "/cast"), false
end

local function last_dimension(graph, tensor, name, dtype)
  local shape = tf.shape(graph, tensor, name .. "/input_shape",
    dtype or tensor_dtype(tensor))
  local begin = tf.constant(graph, { -1 }, name .. "/begin", "int32")
  local limit = tf.constant(graph, { 2147483647 }, name .. "/end", "int32")
  local stride = tf.constant(graph, { 1 }, name .. "/stride", "int32")
  local desc = graph:new_operation("StridedSlice", name .. "/slice")
  desc:add_input(shape)
  desc:add_input(begin)
  desc:add_input(limit)
  desc:add_input(stride)
  desc:set_type("T", "int32")
  desc:set_type("Index", "int32")
  desc:set_int("begin_mask", 0)
  desc:set_int("end_mask", 0)
  desc:set_int("ellipsis_mask", 0)
  desc:set_int("new_axis_mask", 0)
  desc:set_int("shrink_axis_mask", 0)
  local sliced = desc:finish()
  return tf.reshape(graph, sliced, {}, name .. "/scalar", "int32")
end

local function class_count(graph, predictions, labels, pred_one_hot,
    label_one_hot, options, name)
  if options.num_classes ~= nil then
    return tf.constant(graph, options.num_classes, name .. "/count", "int32")
  end
  if label_one_hot then
    return last_dimension(graph, labels, name .. "/label_dimension")
  end
  if pred_one_hot then
    return last_dimension(graph, predictions, name .. "/pred_dimension")
  end
  local label_classes = cast_to_int64(graph, labels, name .. "/label_int")
  local pred_classes = cast_to_int64(graph, predictions, name .. "/pred_int")
  local label_max = tf.reduce_max(graph, label_classes, { 0 },
    name .. "/label_max", "int64", false)
  local pred_max = tf.reduce_max(graph, pred_classes, { 0 },
    name .. "/pred_max", "int64", false)
  local maximum = tf.maximum(graph, label_max, pred_max, name .. "/maximum",
    "int64")
  local one = tf.constant(graph, 1, name .. "/one", "int64")
  local two = tf.constant(graph, 2, name .. "/two", "int64")
  local count = tf.maximum(graph, tf.add(graph, maximum, one,
    name .. "/plus_one", "int64"), two, name .. "/at_least_two", "int64")
  return tf.cast(graph, count, "int64", "int32", name .. "/count")
end

local function one_hot_classes(graph, indices, depth, name)
  local depth_op = depth
  if type(depth) == "number" then
    depth_op = tf.constant(graph, depth, name .. "/depth", "int32")
  end
  local desc = graph:new_operation("OneHot", name)
  desc:add_input(indices)
  desc:add_input(depth_op)
  desc:add_input(tf.constant(graph, 1, name .. "/on", "float32"))
  desc:add_input(tf.constant(graph, 0, name .. "/off", "float32"))
  desc:set_type("T", "float32")
  desc:set_type("TI", "int64")
  desc:set_int("axis", -1)
  return desc:finish()
end

local function validate_num_classes(value, name)
  if value == nil then return end
  if type(value) ~= "number" or value % 1 ~= 0 or value < 2 then
    error(name .. " requires num_classes to be an integer >= 2", 4)
  end
end

local function multiclass_counts(graph, predictions, labels, options, name)
  local pred_classes, pred_one_hot = tensor_classes(graph, predictions,
    options, "predictions_one_hot", name .. "/predictions")
  local label_classes, label_one_hot = tensor_classes(graph, labels, options,
    "labels_one_hot", name .. "/labels")
  local count = class_count(graph, predictions, labels, pred_one_hot,
    label_one_hot, options, name .. "/classes")
  local pred_hot = one_hot_classes(graph, pred_classes, count,
    name .. "/predicted_one_hot")
  local label_hot = one_hot_classes(graph, label_classes, count,
    name .. "/labels_one_hot")
  local pred_support = tf.reduce_sum(graph, pred_hot, { 0 },
    name .. "/predicted_support", "float32", false)
  local label_support = tf.reduce_sum(graph, label_hot, { 0 },
    name .. "/label_support", "float32", false)
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, pred_hot,
    label_hot, name .. "/true_positive_tensor", "float32"), { 0 },
    name .. "/true_positive", "float32", false)
  local false_positive = tf.sub(graph, pred_support, true_positive,
    name .. "/false_positive", "float32")
  local false_negative = tf.sub(graph, label_support, true_positive,
    name .. "/false_negative", "float32")
  return true_positive, false_positive, false_negative, label_support
end

local function multiclass_average_score(graph, predictions, labels, options,
    name, kind)
  local average = options.average or "macro"
  if average ~= "macro" and average ~= "micro" and average ~= "weighted" then
    error(name .. " average must be 'macro', 'micro', or 'weighted'", 4)
  end
  local true_positive, false_positive, false_negative, label_support =
    multiclass_counts(graph, predictions, labels, options, name)
  if average == "micro" then
    true_positive = Ops.sum_all(graph, true_positive, name .. "/tp_total",
      "float32")
    false_positive = Ops.sum_all(graph, false_positive, name .. "/fp_total",
      "float32")
    false_negative = Ops.sum_all(graph, false_negative, name .. "/fn_total",
      "float32")
  end
  local two = tf.constant(graph, 2, name .. "/two", "float32")
  local per_class
  if kind == "f1" then
    per_class = Ops.clean_div(graph, tf.mul(graph, two, true_positive,
      name .. "/numerator", "float32"), tf.add(graph, tf.mul(graph, two,
      true_positive, name .. "/two_tp", "float32"), tf.add(graph,
      false_positive, false_negative, name .. "/errors", "float32"),
      name .. "/denominator", "float32"), name .. "/per_class", "float32")
  elseif kind == "precision" then
    per_class = Ops.clean_div(graph, true_positive, tf.add(graph,
      true_positive, false_positive, name .. "/predicted_positive", "float32"),
      name .. "/per_class", "float32")
  elseif kind == "recall" then
    per_class = Ops.clean_div(graph, true_positive, tf.add(graph,
      true_positive, false_negative, name .. "/actual_positive", "float32"),
      name .. "/per_class", "float32")
  else
    error("unknown multiclass score kind " .. tostring(kind), 4)
  end
  if average == "macro" then
    return tf.reduce_mean(graph, per_class, { 0 }, name, "float32", false)
  end
  if average == "micro" then return per_class end
  local weighted = tf.mul(graph, per_class, label_support,
    name .. "/weighted", "float32")
  return Ops.clean_div(graph, Ops.sum_all(graph, weighted,
    name .. "/weighted_sum", "float32"), Ops.sum_all(graph, label_support,
    name .. "/support_sum", "float32"), name, "float32")
end

local function multiclass_f1(graph, predictions, labels, options, name)
  return multiclass_average_score(graph, predictions, labels, options, name,
    "f1")
end

local function is_multiclass_request(options)
  return options.average ~= nil or options.num_classes ~= nil or
    options.predictions_one_hot ~= nil or options.labels_one_hot ~= nil
end

-- Area under the ROC or precision-recall curve for binary predictions.  The
-- threshold sweep, endpoint epsilon, and summation methods follow
-- tf.keras.metrics.AUC; predictions are flattened into one label dimension.
function Metrics.auc(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "auc"
  local dtype = options.dtype or "float32"
  local curve = string.upper(options.curve or "ROC")
  if curve ~= "ROC" and curve ~= "PR" then
    error(name .. " curve must be 'ROC' or 'PR'", 4)
  end
  local summation = string.upper(options.summation_method or "interpolation")
  if summation ~= "INTERPOLATION" and summation ~= "MINORING" and
      summation ~= "MAJORING" then
    error(name .. " summation_method must be 'interpolation', 'minoring', " ..
      "or 'majoring'", 4)
  end
  local thresholds, count = auc_thresholds(options, name)
  local tp, fp, fn, tn = thresholded_counts(graph, predictions, labels,
    thresholds, options.from_logits == true, name, dtype)
  local recall = true_positive_rate(graph, tp, fn, name .. "/recall", dtype)

  if curve == "PR" and summation == "INTERPOLATION" then
    local length = count - 1
    local tp_previous = vector_slice(graph, tp, 0, length,
      name .. "/tp_previous", dtype)
    local tp_next = vector_slice(graph, tp, 1, length, name .. "/tp_next",
      dtype)
    local fp_previous = vector_slice(graph, fp, 0, length,
      name .. "/fp_previous", dtype)
    local fp_next = vector_slice(graph, fp, 1, length, name .. "/fp_next",
      dtype)
    local fn_next = vector_slice(graph, fn, 1, length, name .. "/fn_next",
      dtype)
    local predicted_previous = tf.add(graph, tp_previous, fp_previous,
      name .. "/predicted_previous", dtype)
    local predicted_next = tf.add(graph, tp_next, fp_next,
      name .. "/predicted_next", dtype)
    local dtp = tf.sub(graph, tp_previous, tp_next, name .. "/dtp", dtype)
    local dp = tf.sub(graph, predicted_previous, predicted_next,
      name .. "/dp", dtype)
    local zero = tf.constant(graph, 0, name .. "/pr_zero", dtype)
    local one = tf.constant(graph, 1, name .. "/pr_one", dtype)
    local slope = Ops.clean_div(graph, dtp, Ops.maximum(graph, dp, zero,
      name .. "/dp_safe", dtype), name .. "/prec_slope", dtype)
    local intercept = tf.sub(graph, tp_next, tf.mul(graph, slope,
      predicted_next, name .. "/slope_times_predicted", dtype),
      name .. "/intercept", dtype)
    local both_positive = tf.logical_and(graph, Ops.greater(graph,
      predicted_previous, zero, name .. "/previous_positive", dtype),
      Ops.greater(graph, predicted_next, zero, name .. "/next_positive", dtype),
      name .. "/both_positive")
    local ratio = Ops.clean_div(graph, predicted_previous,
      Ops.maximum(graph, predicted_next, zero, name .. "/predicted_next_safe",
        dtype), name .. "/ratio", dtype)
    local ones = tf.add(graph, tf.mul(graph, predicted_next, zero,
      name .. "/ones_base", dtype), one, name .. "/ones", dtype)
    local safe_ratio = tf.where(graph, both_positive, ratio, ones,
      name .. "/safe_ratio", dtype)
    local log_ratio = tf.log(graph, safe_ratio, name .. "/log_ratio", dtype)
    local numerator = tf.mul(graph, slope, tf.add(graph, dtp,
      tf.mul(graph, intercept, log_ratio, name .. "/intercept_term", dtype),
      name .. "/increment_numerator", dtype), name .. "/increment_numerator_scaled",
      dtype)
    local denominator = Ops.maximum(graph, tf.add(graph, tp_next, fn_next,
      name .. "/positive_next", dtype), zero, name .. "/positive_next_safe",
      dtype)
    local increments = Ops.clean_div(graph, numerator, denominator,
      name .. "/pr_increment", dtype)
    return Ops.sum_all(graph, increments, name, dtype)
  end

  local x, y
  if curve == "ROC" then
    x = Ops.clean_div(graph, fp, tf.add(graph, fp, tn,
      name .. "/actual_negative", dtype), name .. "/false_positive_rate", dtype)
    y = recall
  else
    x = recall
    y = Ops.clean_div(graph, tp, tf.add(graph, tp, fp,
      name .. "/predicted_positive", dtype), name .. "/precision", dtype)
  end
  local length = count - 1
  local x_previous = vector_slice(graph, x, 0, length,
    name .. "/x_previous", dtype)
  local x_next = vector_slice(graph, x, 1, length, name .. "/x_next", dtype)
  local y_previous = vector_slice(graph, y, 0, length,
    name .. "/y_previous", dtype)
  local y_next = vector_slice(graph, y, 1, length, name .. "/y_next", dtype)
  local heights
  if summation == "INTERPOLATION" then
    heights = tf.div(graph, tf.add(graph, y_previous, y_next,
      name .. "/height_sum", dtype), tf.constant(graph, 2,
      name .. "/two", dtype), name .. "/heights", dtype)
  elseif summation == "MINORING" then
    heights = Ops.minimum(graph, y_previous, y_next, name .. "/heights", dtype)
  else
    heights = Ops.maximum(graph, y_previous, y_next, name .. "/heights", dtype)
  end
  local widths = tf.sub(graph, x_previous, x_next, name .. "/widths", dtype)
  local terms = tf.mul(graph, widths, heights, name .. "/terms", dtype)
  return Ops.sum_all(graph, terms, name, dtype)
end

function Metrics.f1_score(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "f1_score"
  validate_num_classes(options.num_classes, name)
  local tp, fp, fn
  if options.class_id ~= nil then
    tp, fp, fn = class_id_counts(graph, predictions, labels, options, name)
  else
    if is_multiclass_request(options) then
      return multiclass_f1(graph, predictions, labels, options, name)
    end
    tp, fp, fn = binary_counts(graph, predictions, labels,
      options.threshold or 0.5, name)
  end
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), tp, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, fp, fn,
    name .. "/errors", "float32"), name .. "/denominator", "float32")
  return Ops.clean_div(graph, numerator, denominator, name, "float32")
end

-- Precision, mirroring f1_score's binary/multiclass API.  Binary predictions
-- are thresholded with `options.threshold`; multiclass inputs use
-- `options.average = "macro" | "micro" | "weighted"` (default "macro").
function Metrics.precision(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "precision"
  validate_num_classes(options.num_classes, name)
  local tp, fp
  if options.class_id ~= nil then
    tp, fp = class_id_counts(graph, predictions, labels, options, name)
  else
    if is_multiclass_request(options) then
      return multiclass_average_score(graph, predictions, labels, options,
        name, "precision")
    end
    tp, fp = binary_counts(graph, predictions, labels,
      options.threshold or 0.5, name)
  end
  return Ops.clean_div(graph, tp, tf.add(graph, tp, fp,
    name .. "/predicted_positive", "float32"), name, "float32")
end

Metrics.Precision = Metrics.precision

-- Recall (sensitivity), with the same binary and multiclass options as
-- precision.
function Metrics.recall(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "recall"
  validate_num_classes(options.num_classes, name)
  local tp, fn, _
  if options.class_id ~= nil then
    tp, _, fn = class_id_counts(graph, predictions, labels, options, name)
  else
    if is_multiclass_request(options) then
      return multiclass_average_score(graph, predictions, labels, options,
        name, "recall")
    end
    tp, _, fn = binary_counts(graph, predictions, labels,
      options.threshold or 0.5, name)
  end
  return Ops.clean_div(graph, tp, tf.add(graph, tp, fn,
    name .. "/actual_positive", "float32"), name, "float32")
end

Metrics.Recall = Metrics.recall

-- Best sensitivity whose operating point has specificity >= the requested
-- value, following tf.keras.metrics.SensitivityAtSpecificity.
function Metrics.sensitivity_at_specificity(graph, predictions, labels,
    specificity, options)
  if type(specificity) == "table" and options == nil then
    options = specificity
    specificity = options.specificity
  end
  options = options or {}
  if specificity == nil then specificity = options.specificity end
  if not finite_number(specificity) or specificity < 0 or specificity > 1 then
    error("sensitivity_at_specificity specificity must be in [0, 1]", 4)
  end
  local name = options.name or "sensitivity_at_specificity"
  local dtype = options.dtype or "float32"
  local thresholds = sensitivity_thresholds(options.num_thresholds, name)
  local tp, fp, fn, tn = thresholded_counts(graph, predictions, labels,
    thresholds, options.from_logits == true, name, dtype)
  local sensitivity = true_positive_rate(graph, tp, fn,
    name .. "/sensitivity", dtype)
  local specificity_values = Ops.clean_div(graph, tn, tf.add(graph, tn, fp,
    name .. "/actual_negative", dtype), name .. "/specificity", dtype)
  return max_under_constraint(graph, specificity_values, sensitivity,
    specificity, name, dtype)
end

Metrics.SensitivityAtSpecificity = Metrics.sensitivity_at_specificity

-- Best specificity whose operating point has sensitivity >= the requested
-- value, following tf.keras.metrics.SpecificityAtSensitivity.
function Metrics.specificity_at_sensitivity(graph, predictions, labels,
    sensitivity, options)
  if type(sensitivity) == "table" and options == nil then
    options = sensitivity
    sensitivity = options.sensitivity
  end
  options = options or {}
  if sensitivity == nil then sensitivity = options.sensitivity end
  if not finite_number(sensitivity) or sensitivity < 0 or sensitivity > 1 then
    error("specificity_at_sensitivity sensitivity must be in [0, 1]", 4)
  end
  local name = options.name or "specificity_at_sensitivity"
  local dtype = options.dtype or "float32"
  local thresholds = sensitivity_thresholds(options.num_thresholds, name)
  local tp, fp, fn, tn = thresholded_counts(graph, predictions, labels,
    thresholds, options.from_logits == true, name, dtype)
  local sensitivity_values = true_positive_rate(graph, tp, fn,
    name .. "/sensitivity", dtype)
  local specificity = Ops.clean_div(graph, tn, tf.add(graph, tn, fp,
    name .. "/actual_negative", dtype), name .. "/specificity", dtype)
  return max_under_constraint(graph, sensitivity_values, specificity,
    sensitivity, name, dtype)
end

Metrics.SpecificityAtSensitivity = Metrics.specificity_at_sensitivity

-- Best precision whose operating point has recall >= the requested value,
-- following tf.keras.metrics.PrecisionAtRecall.
function Metrics.precision_at_recall(graph, predictions, labels, recall,
    options)
  if type(recall) == "table" and options == nil then
    options = recall
    recall = options.recall
  end
  options = options or {}
  if recall == nil then recall = options.recall end
  if not finite_number(recall) or recall < 0 or recall > 1 then
    error("precision_at_recall recall must be in [0, 1]", 4)
  end
  local name = options.name or "precision_at_recall"
  local dtype = options.dtype or "float32"
  local thresholds = sensitivity_thresholds(options.num_thresholds, name)
  local tp, fp, fn = thresholded_counts(graph, predictions, labels,
    thresholds, options.from_logits == true, name, dtype)
  local recall_values = true_positive_rate(graph, tp, fn,
    name .. "/recall", dtype)
  local precision = Ops.clean_div(graph, tp, tf.add(graph, tp, fp,
    name .. "/predicted_positive", dtype), name .. "/precision", dtype)
  return max_under_constraint(graph, recall_values, precision, recall, name,
    dtype)
end

Metrics.PrecisionAtRecall = Metrics.precision_at_recall

-- Best recall whose operating point has precision >= the requested value,
-- following tf.keras.metrics.RecallAtPrecision.
function Metrics.recall_at_precision(graph, predictions, labels, precision,
    options)
  if type(precision) == "table" and options == nil then
    options = precision
    precision = options.precision
  end
  options = options or {}
  if precision == nil then precision = options.precision end
  if not finite_number(precision) or precision < 0 or precision > 1 then
    error("recall_at_precision precision must be in [0, 1]", 4)
  end
  local name = options.name or "recall_at_precision"
  local dtype = options.dtype or "float32"
  local thresholds = sensitivity_thresholds(options.num_thresholds, name)
  local tp, fp, fn = thresholded_counts(graph, predictions, labels,
    thresholds, options.from_logits == true, name, dtype)
  local precision_values = Ops.clean_div(graph, tp, tf.add(graph, tp, fp,
    name .. "/predicted_positive", dtype), name .. "/precision", dtype)
  local recall = true_positive_rate(graph, tp, fn, name .. "/recall", dtype)
  return max_under_constraint(graph, precision_values, recall, precision, name,
    dtype)
end

Metrics.RecallAtPrecision = Metrics.recall_at_precision

function Metrics.fbeta_score(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "fbeta_score"
  local beta = options.beta or 2
  local threshold = options.threshold or 0.5
  local tp, fp, fn = binary_counts(graph, predictions, labels, threshold, name)
  local beta2 = tf.constant(graph, beta * beta, name .. "/beta2", "float32")
  local numerator = tf.mul(graph, tf.add(graph, tf.constant(graph, 1,
    name .. "/one_plus_beta", "float32"), beta2,
    name .. "/one_plus_beta2", "float32"), tp, name .. "/numerator",
    "float32")
  local denominator = tf.add(graph, numerator,
    tf.add(graph, tf.mul(graph, beta2, fp, name .. "/beta2_fp", "float32"), fn,
      name .. "/beta2_fp_fn", "float32"), name .. "/denominator", "float32")
  return Ops.clean_div(graph, numerator, denominator, name, "float32")
end

function Metrics.matthews_corrcoef(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "matthews_corrcoef"
  local tp, fp, fn, tn = binary_counts(graph, predictions, labels,
    options.threshold or 0.5, name)
  local numerator = tf.sub(graph, tf.mul(graph, tp, tn, name .. "/tp_tn",
    "float32"), tf.mul(graph, fp, fn, name .. "/fp_fn", "float32"),
    name .. "/numerator", "float32")
  local a = tf.add(graph, tp, fp, name .. "/tp_fp", "float32")
  local b = tf.add(graph, tp, fn, name .. "/tp_fn", "float32")
  local c = tf.add(graph, tn, fp, name .. "/tn_fp", "float32")
  local d = tf.add(graph, tn, fn, name .. "/tn_fn", "float32")
  local product = tf.mul(graph, tf.mul(graph, a, b, name .. "/ab", "float32"),
    tf.mul(graph, c, d, name .. "/cd", "float32"), name .. "/product",
    "float32")
  return Ops.clean_div(graph, numerator, tf.sqrt(graph, product,
    name .. "/denominator", "float32"), name, "float32")
end

function Metrics.r_square(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "r_square"
  local labels_float = tf.cast(graph, labels, labels.dtype or "float32",
    "float32", name .. "/labels")
  local mean = tf.reduce_mean(graph, labels_float, { 0 }, name .. "/mean",
    "float32", true)
  local residual = tf.sub(graph, labels_float, predictions,
    name .. "/residual", "float32")
  local total = tf.sub(graph, labels_float, mean, name .. "/total", "float32")
  local ss_res = Ops.sum_all(graph, tf.square(graph, residual,
    name .. "/squared_residual", "float32"), name .. "/ss_res", "float32")
  local ss_tot = Ops.sum_all(graph, tf.square(graph, total,
    name .. "/squared_total", "float32"), name .. "/ss_tot", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    Ops.clean_div(graph, ss_res, ss_tot, name .. "/ratio", "float32"),
    name, "float32")
end

local function is_graph_tensor(value)
  return type(value) == "table" and value.oper ~= nil
end

local function resolve_kappa_weights(options, name)
  local scheme = options.weights or options.weightage or "none"
  if scheme ~= "none" and scheme ~= "linear" and scheme ~= "quadratic" then
    error(name .. " weights must be 'none', 'linear', or 'quadratic'", 4)
  end
  return scheme
end

local function transpose_2d(graph, input, name)
  local perm = tf.constant(graph, { 1, 0 }, name .. "/perm", "int32")
  local desc = graph:new_operation("Transpose", name)
  desc:add_input(input)
  desc:add_input(perm)
  desc:set_type("T", "float32")
  desc:set_type("Tperm", "int32")
  return desc:finish()
end

local function class_range(graph, count, name)
  local start = tf.constant(graph, 0, name .. "/start", "int32")
  local delta = tf.constant(graph, 1, name .. "/delta", "int32")
  local desc = graph:new_operation("Range", name)
  desc:add_input(start)
  desc:add_input(count)
  desc:add_input(delta)
  desc:set_type("Tidx", "int32")
  return desc:finish()
end

local function identity_matrix(graph, count, name)
  local indices = class_range(graph, count, name .. "/indices")
  local row = tf.reshape(graph, indices, { -1, 1 }, name .. "/row", "int32")
  local column = tf.reshape(graph, indices, { 1, -1 }, name .. "/column",
    "int32")
  local desc = graph:new_operation("Equal", name .. "/equal")
  desc:add_input(row)
  desc:add_input(column)
  desc:set_type("T", "int32")
  return tf.cast(graph, desc:finish(), "bool", "float32", name .. "/matrix")
end

local function kappa_weights(graph, count, scheme, name)
  local indices = class_range(graph, count, name .. "/indices")
  local row = tf.reshape(graph, indices, { -1, 1 }, name .. "/row", "int32")
  local column = tf.reshape(graph, indices, { 1, -1 }, name .. "/column",
    "int32")
  if scheme == "none" then
    local desc = graph:new_operation("Equal", name .. "/equal")
    desc:add_input(row)
    desc:add_input(column)
    desc:set_type("T", "int32")
    return tf.cast(graph, desc:finish(), "bool", "float32", name .. "/weights")
  end
  local difference = tf.abs(graph, tf.sub(graph, row, column,
    name .. "/difference", "int32"), name .. "/absolute", "int32")
  local difference_float = tf.cast(graph, difference, "int32", "float32",
    name .. "/difference_float")
  local one = tf.constant(graph, 1, name .. "/one", "int32")
  local denominator = tf.cast(graph, tf.sub(graph, count, one,
    name .. "/classes_minus_one", "int32"), "int32", "float32",
    name .. "/denominator")
  local distance = tf.div(graph, difference_float, denominator,
    name .. "/distance", "float32")
  if scheme == "linear" then
    return tf.sub(graph, tf.constant(graph, 1, name .. "/one_float",
      "float32"), distance, name .. "/weights", "float32")
  end
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_float_q",
    "float32"), tf.mul(graph, distance, distance, name .. "/squared",
    "float32"), name .. "/weights", "float32")
end

local function weighted_kappa(graph, confusion, count, scheme, name)
  local total = Ops.sum_all(graph, confusion, name .. "/total", "float32")
  local weights = kappa_weights(graph, count, scheme, name .. "/weights")
  local observed = Ops.clean_div(graph, Ops.sum_all(graph, tf.mul(graph,
    confusion, weights, name .. "/weighted_confusion", "float32"),
    name .. "/observed_sum", "float32"), total, name .. "/observed", "float32")
  local actual = tf.reduce_sum(graph, confusion, { 1 }, name .. "/actual",
    "float32", false)
  local predicted = tf.reduce_sum(graph, confusion, { 0 },
    name .. "/predicted", "float32", false)
  local actual_matrix = tf.reshape(graph, actual, { -1, 1 },
    name .. "/actual_matrix", "float32")
  local predicted_matrix = tf.reshape(graph, predicted, { 1, -1 },
    name .. "/predicted_matrix", "float32")
  local expected_counts = tf.mul(graph, actual_matrix, predicted_matrix,
    name .. "/expected_counts", "float32")
  local expected = Ops.clean_div(graph, Ops.sum_all(graph, tf.mul(graph,
    expected_counts, weights, name .. "/expected_weighted", "float32"),
    name .. "/expected_sum", "float32"), tf.mul(graph, total, total,
    name .. "/total_square", "float32"), name .. "/expected", "float32")
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  return Ops.clean_div(graph, tf.sub(graph, observed, expected,
    name .. "/difference", "float32"), tf.sub(graph, one, expected,
    name .. "/one_minus_expected", "float32"), name, "float32")
end

local function multiclass_confusion(graph, predictions, labels, options, name)
  local pred_classes, pred_one_hot = tensor_classes(graph, predictions,
    options, "predictions_one_hot", name .. "/predictions")
  local label_classes, label_one_hot = tensor_classes(graph, labels, options,
    "labels_one_hot", name .. "/labels")
  local count = class_count(graph, predictions, labels, pred_one_hot,
    label_one_hot, options, name .. "/classes")
  local pred_hot = one_hot_classes(graph, pred_classes, count,
    name .. "/predicted_one_hot")
  local label_hot = one_hot_classes(graph, label_classes, count,
    name .. "/labels_one_hot")
  local label_transposed = transpose_2d(graph, label_hot,
    name .. "/labels_transposed")
  return tf.matmul(graph, label_transposed, pred_hot, name .. "/matrix",
    "float32"), count
end

-- Mean intersection-over-union, matching tfa.metrics.MeanIoU.  Classes whose
-- union is zero are excluded from the mean; an all-empty batch returns zero.
function Metrics.mean_iou(graph, predictions, labels, num_classes, options)
  if type(num_classes) == "table" and options == nil then
    options = num_classes
    num_classes = options.num_classes
  end
  options = options or {}
  local name = options.name or "mean_iou"
  if num_classes ~= nil then
    validate_num_classes(num_classes, name)
    options.num_classes = num_classes
  end
  local pred_classes, pred_one_hot = tensor_classes(graph, predictions,
    options, "predictions_one_hot", name .. "/predictions")
  local label_classes, label_one_hot = tensor_classes(graph, labels, options,
    "labels_one_hot", name .. "/labels")
  local count = class_count(graph, predictions, labels, pred_one_hot,
    label_one_hot, options, name .. "/classes")
  local pred_hot = one_hot_classes(graph, pred_classes, count,
    name .. "/predicted_one_hot")
  local label_hot = one_hot_classes(graph, label_classes, count,
    name .. "/labels_one_hot")
  local confusion = tf.matmul(graph, transpose_2d(graph, label_hot,
    name .. "/labels_transposed"), pred_hot, name .. "/matrix", "float32")
  local diagonal = tf.reduce_sum(graph, tf.mul(graph, confusion,
    identity_matrix(graph, count, name .. "/identity"),
    name .. "/true_positive_tensor", "float32"), { 0 },
    name .. "/true_positive", "float32", false)
  local actual = tf.reduce_sum(graph, confusion, { 1 }, name .. "/actual",
    "float32", false)
  local predicted = tf.reduce_sum(graph, confusion, { 0 },
    name .. "/predicted", "float32", false)
  local union = tf.sub(graph, tf.add(graph, actual, predicted,
    name .. "/union_sum", "float32"), diagonal, name .. "/union", "float32")
  local valid = Ops.greater(graph, union, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/valid", "float32")
  local valid_count = Ops.sum_all(graph, tf.cast(graph, valid, "bool",
    "float32", name .. "/valid_float"), name .. "/valid_count", "float32")
  local iou = Ops.clean_div(graph, diagonal, union, name .. "/iou", "float32")
  return Ops.clean_div(graph, Ops.sum_all(graph, iou, name .. "/iou_sum",
    "float32"), valid_count, name, "float32")
end

Metrics.MeanIoU = Metrics.mean_iou

local function binary_matrix(graph, tensor, options, name)
  local dtype = tensor_dtype(tensor, options.dtype or "float32")
  local value = tensor
  if options.from_logits == true then
    value = tf.nn.sigmoid(graph, value, name .. "/sigmoid", dtype)
  end
  if options.threshold ~= nil then
    local threshold = tf.constant(graph, options.threshold,
      name .. "/threshold", dtype)
    local positive = Ops.greater(graph, value, threshold,
      name .. "/greater", dtype)
    return tf.cast(graph, positive, "bool", "float32", name .. "/binary")
  end
  return tf.cast(graph, value, dtype, "float32", name .. "/binary")
end

-- Multilabel confusion matrix, matching tfa.metrics.MultiLabelConfusionMatrix.
-- Returns a [num_classes, 2, 2] tensor whose rows are [true label] and columns
-- are [predicted label], so each class matrix is [[TN, FP], [FN, TP]].
function Metrics.multilabel_confusion_matrix(graph, predictions, labels,
    num_classes, options)
  if type(num_classes) == "table" and options == nil then
    options = num_classes
    num_classes = options.num_classes
  end
  options = options or {}
  local name = options.name or "multilabel_confusion_matrix"
  if num_classes == nil then num_classes = options.num_classes end
  validate_num_classes(num_classes, name)
  local predicted = binary_matrix(graph, predictions, options,
    name .. "/predictions")
  local truth = binary_matrix(graph, labels, options, name .. "/labels")
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, truth, predicted,
    name .. "/true_positive_tensor", "float32"), { 0 },
    name .. "/true_positive", "float32", false)
  local predicted_sum = tf.reduce_sum(graph, predicted, { 0 },
    name .. "/predicted_sum", "float32", false)
  local truth_sum = tf.reduce_sum(graph, truth, { 0 },
    name .. "/truth_sum", "float32", false)
  local false_positive = tf.sub(graph, predicted_sum, true_positive,
    name .. "/false_positive", "float32")
  local false_negative = tf.sub(graph, truth_sum, true_positive,
    name .. "/false_negative", "float32")
  local truth_negative = tf.sub(graph, one, truth,
    name .. "/truth_negative", "float32")
  local predicted_negative = tf.sub(graph, one, predicted,
    name .. "/predicted_negative", "float32")
  local true_negative = tf.reduce_sum(graph, tf.mul(graph, truth_negative,
    predicted_negative, name .. "/true_negative_tensor", "float32"), { 0 },
    name .. "/true_negative", "float32", false)
  local components = { true_negative, false_positive, false_negative,
    true_positive }
  local columns = {}
  for index = 1, #components do
    columns[index] = tf.expand_dims(graph, components[index], 1,
      name .. "/component_" .. index, "float32")
  end
  local flat = tf.concat(graph, columns, 1, name .. "/flat", "float32")
  return tf.reshape(graph, flat, { num_classes, 2, 2 }, name, "float32")
end

Metrics.MultiLabelConfusionMatrix = Metrics.multilabel_confusion_matrix

function Metrics.cohen_kappa(graph, predictions, labels, options)
  if not is_graph_tensor(labels) then
    if options == nil then options = labels end
    labels = nil
  end
  options = options or {}
  local name = options.name or "cohen_kappa"
  validate_num_classes(options.num_classes, name)
  local scheme = resolve_kappa_weights(options, name)
  local confusion_matrix = labels == nil or options.confusion_matrix == true or
    options.is_confusion_matrix == true
  local multiclass = confusion_matrix or options.num_classes ~= nil or
    options.weights ~= nil or options.weightage ~= nil
  if multiclass then
    local confusion, count
    if confusion_matrix then
      confusion = tf.cast(graph, predictions, tensor_dtype(predictions),
        "float32", name .. "/confusion")
      if options.num_classes ~= nil then
        count = tf.constant(graph, options.num_classes, name .. "/classes",
          "int32")
      else
        count = last_dimension(graph, predictions, name .. "/classes")
      end
    else
      confusion, count = multiclass_confusion(graph, predictions, labels,
        options, name)
    end
    return weighted_kappa(graph, confusion, count, scheme, name)
  end
  local tp, fp, fn, tn = binary_counts(graph, predictions, labels,
    options.threshold or 0.5, name)
  local total = tf.add(graph, tf.add(graph, tp, fp, name .. "/total_pos",
    "float32"), tf.add(graph, fn, tn, name .. "/total_neg", "float32"),
    name .. "/total", "float32")
  local observed = Ops.clean_div(graph, tf.add(graph, tp, tn,
    name .. "/observed_correct", "float32"), total, name .. "/observed",
    "float32")
  local expected_positive = tf.mul(graph, tf.add(graph, tp, fp,
    name .. "/predicted_positive", "float32"), tf.add(graph, tp, fn,
    name .. "/actual_positive", "float32"), name .. "/expected_positive",
    "float32")
  local expected_negative = tf.mul(graph, tf.add(graph, tn, fp,
    name .. "/predicted_negative", "float32"), tf.add(graph, tn, fn,
    name .. "/actual_negative", "float32"), name .. "/expected_negative",
    "float32")
  local expected_total = tf.mul(graph, total, total, name .. "/total_square",
    "float32")
  local expected = Ops.clean_div(graph, tf.add(graph, expected_positive,
    expected_negative, name .. "/expected_sum", "float32"), expected_total,
    name .. "/expected", "float32")
  local one = tf.constant(graph, 1, name .. "/one_kappa", "float32")
  return Ops.clean_div(graph, tf.sub(graph, observed, expected,
    name .. "/difference", "float32"), tf.sub(graph, one, expected,
    name .. "/one_minus_expected", "float32"), name, "float32")
end

function Metrics.pearson_correlation(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "pearson_correlation"
  local labels_float = tf.cast(graph, labels, labels.dtype or "float32",
    "float32", name .. "/labels")
  local mean_prediction = tf.reduce_mean(graph, predictions, { 0 },
    name .. "/prediction_mean", "float32", true)
  local mean_label = tf.reduce_mean(graph, labels_float, { 0 },
    name .. "/label_mean", "float32", true)
  local centered_prediction = tf.sub(graph, predictions, mean_prediction,
    name .. "/prediction_centered", "float32")
  local centered_label = tf.sub(graph, labels_float, mean_label,
    name .. "/label_centered", "float32")
  local covariance = Ops.sum_all(graph, tf.mul(graph, centered_prediction,
    centered_label, name .. "/covariance_tensor", "float32"),
    name .. "/covariance", "float32")
  local pred_square = Ops.sum_all(graph, tf.square(graph, centered_prediction,
    name .. "/prediction_square", "float32"), name .. "/pred_square",
    "float32")
  local label_square = Ops.sum_all(graph, tf.square(graph, centered_label,
    name .. "/label_square", "float32"), name .. "/label_square_sum",
    "float32")
  local denominator = tf.sqrt(graph, tf.mul(graph, pred_square, label_square,
    name .. "/product", "float32"), name .. "/denominator", "float32")
  return Ops.clean_div(graph, covariance, denominator, name, "float32")
end

-- Geometric mean of all elements in a tensor, following
-- tfa.metrics.GeometricMean.
function Metrics.geometric_mean(graph, values, options)
  options = options or {}
  local name = options.name or "geometric_mean"
  local dtype = options.dtype or values.dtype or "float32"
  values = tf.cast(graph, values, values.dtype or dtype, dtype,
    name .. "/values")
  local logarithms = tf.log(graph, values, name .. "/log", dtype)
  local total = Ops.sum_all(graph, logarithms, name .. "/total", dtype)
  local ones = tf.add(graph, tf.mul(graph, values, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/zero_values", dtype),
    tf.constant(graph, 1, name .. "/one", dtype), name .. "/ones", dtype)
  local count = Ops.sum_all(graph, ones, name .. "/count", dtype)
  return tf.exp(graph, tf.div(graph, total, count, name .. "/log_mean", dtype),
    name, dtype)
end

Metrics.GeometricMean = Metrics.geometric_mean

-- Harmonic mean of all elements in a tensor, following
-- tfa.metrics.HarmonicMean.
function Metrics.harmonic_mean(graph, values, options)
  options = options or {}
  local name = options.name or "harmonic_mean"
  local dtype = options.dtype or values.dtype or "float32"
  values = tf.cast(graph, values, values.dtype or dtype, dtype,
    name .. "/values")
  local reciprocal = tf.div(graph, tf.constant(graph, 1, name .. "/one",
    dtype), values, name .. "/reciprocal", dtype)
  local total = Ops.sum_all(graph, reciprocal, name .. "/total", dtype)
  local ones = tf.add(graph, tf.mul(graph, values, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/zero_values", dtype),
    tf.constant(graph, 1, name .. "/ones_one", dtype), name .. "/ones", dtype)
  local count = Ops.sum_all(graph, ones, name .. "/count", dtype)
  return Ops.clean_div(graph, count, total, name, dtype)
end

Metrics.HarmonicMean = Metrics.harmonic_mean

-- Macro F1 for dense one-hot predictions/labels.  Class predictions are
-- compared one-vs-rest and averaged uniformly.
function Metrics.multiclass_f1(graph, predictions, labels, num_classes, options)
  options = options or {}
  local name = options.name or "multiclass_f1"
  if type(num_classes) ~= "number" or num_classes < 2 then
    error("multiclass_f1 requires num_classes >= 2", 3)
  end
  local dtype = "float32"
  local pred_classes = tf.argmax(graph, predictions, 1, name .. "/pred",
    dtype, "int64")
  local label_classes
  if labels.dtype == "int32" or labels.dtype == "int64" then
    label_classes = tf.cast(graph, labels, labels.dtype, "int64",
      name .. "/labels")
  else
    label_classes = tf.argmax(graph, labels, 1, name .. "/label", dtype,
      "int64")
  end
  pred_classes = tf.cast(graph, pred_classes, "int64", "int64",
    name .. "/pred64")
  label_classes = tf.cast(graph, label_classes, "int64", "int64",
    name .. "/label64")
  local epsilon = tf.constant(graph, 1e-8, name .. "/epsilon", dtype)
  local pred_hot = tf.one_hot(graph, pred_classes, num_classes,
    { dtype = dtype, indices_dtype = "int64", name = name .. "/pred_hot" })
  local label_hot = tf.one_hot(graph, label_classes, num_classes,
    { dtype = dtype, indices_dtype = "int64", name = name .. "/label_hot" })
  local total
  for class = 0, num_classes - 1 do
    local axis = tf.one_hot(graph, tf.constant(graph, class,
      name .. "/class_" .. class, "int64"), num_classes,
      { dtype = dtype, indices_dtype = "int64",
        name = name .. "/axis_" .. class })
    local pred_c = tf.reduce_sum(graph, tf.mul(graph, pred_hot, axis,
      name .. "/pred_one_" .. class, dtype), { 0, 1 },
      name .. "/pred_count_" .. class, dtype, false)
    local label_c = tf.reduce_sum(graph, tf.mul(graph, label_hot, axis,
      name .. "/label_one_" .. class, dtype), { 0, 1 },
      name .. "/label_count_" .. class, dtype, false)
    local tp = tf.mul(graph, pred_c, label_c, name .. "/tp_" .. class, dtype)
    local denominator = tf.add(graph, tf.add(graph, pred_c, label_c,
      name .. "/sum_" .. class, dtype), epsilon, name .. "/denom_" .. class,
      dtype)
    local f1 = Ops.clean_div(graph, tf.mul(graph, tf.constant(graph, 2,
      name .. "/two_" .. class, dtype), tp, name .. "/num_" .. class, dtype),
      denominator, name .. "/f1_" .. class, dtype)
    total = total == nil and f1 or tf.add(graph, total, f1,
      name .. "/total_" .. class, dtype)
  end
  return tf.div(graph, total, tf.constant(graph, num_classes,
    name .. "/count", dtype), name, dtype)

end


-- Hamming distance between two tensors, matching tfa.metrics.hamming_distance.
-- The result is the fraction of element positions whose values differ.
function Metrics.hamming_distance(graph, actuals, predictions, options)
  options = options or {}
  local name = options.name or "hamming_distance"
  local dtype = predictions.dtype or actuals.dtype or "float32"
  actuals = tf.cast(graph, actuals, actuals.dtype or dtype, dtype,
    name .. "/actuals")
  predictions = tf.cast(graph, predictions, predictions.dtype or dtype, dtype,
    name .. "/predictions")
  local mismatch = Ops.not_equal(graph, actuals, predictions,
    name .. "/mismatch", dtype)
  local values = tf.cast(graph, mismatch, "bool", "float32",
    name .. "/mismatch_float")
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32")
end

-- Hamming loss, matching tfa.metrics.HammingLoss.  In "multiclass" mode each
-- row is expected to contain one label and the loss is one minus the fraction
-- of rows whose active positions match.  "multilabel" mode counts per-label
-- mismatches.  A nil threshold selects the per-row maximum (with zero rows
-- treated as inactive), like TensorFlow Addons.
function Metrics.hamming_loss(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "hamming_loss"
  local mode = options.mode or "multiclass"
  if mode ~= "multiclass" and mode ~= "multilabel" then
    error("hamming_loss mode must be 'multiclass' or 'multilabel'", 4)
  end
  local dtype = options.dtype or "float32"
  local truth = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/labels")
  local scores = predictions
  local score_dtype = predictions.dtype or dtype
  local predicted
  local threshold = options.threshold
  if threshold == nil then
    local maximum = tf.reduce_max(graph, scores, { 1 }, name .. "/maximum",
      score_dtype, true)
    local at_maximum = Ops.greater_equal(graph, scores, maximum,
      name .. "/at_maximum", score_dtype)
    local absolute = tf.abs(graph, scores, name .. "/absolute", score_dtype)
    local epsilon = tf.constant(graph, 1e-12, name .. "/epsilon", score_dtype)
    local nonzero = Ops.greater(graph, absolute, epsilon, name .. "/nonzero",
      score_dtype)
    predicted = Ops.logical_and(graph, at_maximum, nonzero,
      name .. "/predicted")
  else
    if type(threshold) ~= "number" or threshold ~= threshold or
        threshold == math.huge or threshold == -math.huge then
      error("hamming_loss threshold must be a finite number", 4)
    end
    predicted = Ops.greater(graph, scores, tf.constant(graph, threshold,
      name .. "/threshold", score_dtype), name .. "/predicted", score_dtype)
  end
  local one = tf.constant(graph, 1, name .. "/one", dtype)
  if mode == "multiclass" then
    local zero = tf.constant(graph, 0, name .. "/zero_int", "int32")
    local active = Ops.not_equal(graph, truth, zero, name .. "/active",
      "int32")
    local matched = Ops.logical_and(graph, active, predicted,
      name .. "/matched")
    local matched_float = tf.cast(graph, matched, "bool", dtype,
      name .. "/matched_float")
    local counts = tf.reduce_sum(graph, matched_float, { 1 },
      name .. "/counts", dtype, false)
    local losses = tf.sub(graph, one, counts, name .. "/losses", dtype)
    return tf.reduce_mean(graph, losses, { 0 }, name, dtype)
  end
  local predicted_int = tf.cast(graph, predicted, "bool", "int32",
    name .. "/predicted_int")
  local mismatch = Ops.not_equal(graph, truth, predicted_int,
    name .. "/mismatch", "int32")
  local mismatch_float = tf.cast(graph, mismatch, "bool", dtype,
    name .. "/mismatch_float")
  local counts = tf.reduce_sum(graph, mismatch_float, { 1 },
    name .. "/mismatch_counts", dtype, false)
  local classes
  if options.num_classes ~= nil then
    validate_num_classes(options.num_classes, name)
    classes = tf.constant(graph, options.num_classes, name .. "/classes",
      "int32")
  else
    classes = last_dimension(graph, truth, name .. "/classes", "int32")
  end
  local denominator = tf.cast(graph, classes, "int32", dtype,
    name .. "/denominator")
  local losses = tf.div(graph, counts, denominator, name .. "/losses", dtype)
  return tf.reduce_mean(graph, losses, { 0 }, name, dtype)
end

Metrics.HammingLoss = Metrics.hamming_loss

local function accuracy_reduce(graph, correct, options, name, dtype)
  local values = tf.cast(graph, correct, "bool", dtype, name .. "/values")
  if options.reduction == "sum" then
    return Ops.sum_all(graph, values, name, dtype)
  elseif options.reduction == "none" then
    return Ops.flatten(graph, values, name, dtype)
  end
  return tf.reduce_mean(graph, values, { 0 }, name, dtype)
end

function Metrics.binary_accuracy(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "binary_accuracy"
  local dtype = options.dtype or "float32"
  local predicted, labels_float = binary_predictions(graph, predictions, labels,
    options, name)
  local correct = Ops.equal(graph, predicted, labels_float,
    name .. "/correct", dtype)
  return accuracy_reduce(graph, correct, options, name, dtype)
end

Metrics.BinaryAccuracy = Metrics.binary_accuracy

function Metrics.categorical_accuracy(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "categorical_accuracy"
  local dtype = options.dtype or "float32"
  local prediction_class = tf.argmax(graph, predictions, 1,
    name .. "/prediction_class", dtype, "int64")
  local label_class = tf.argmax(graph, labels, 1, name .. "/label_class",
    dtype, "int64")
  local correct = Ops.equal(graph, prediction_class, label_class,
    name .. "/correct", "int64")
  return accuracy_reduce(graph, correct, options, name, dtype)
end

Metrics.CategoricalAccuracy = Metrics.categorical_accuracy

function Metrics.sparse_categorical_accuracy(graph, predictions, labels,
    options)
  options = options or {}
  local name = options.name or "sparse_categorical_accuracy"
  local dtype = options.dtype or "float32"
  local prediction_class = tf.argmax(graph, predictions, 1,
    name .. "/prediction_class", dtype, "int64")
  local labels_int = tf.cast(graph, labels, labels.dtype or "int32", "int64",
    name .. "/labels")
  local correct = Ops.equal(graph, prediction_class, labels_int,
    name .. "/correct", "int64")
  return accuracy_reduce(graph, correct, options, name, dtype)
end

Metrics.SparseCategoricalAccuracy = Metrics.sparse_categorical_accuracy

local function top_k_correct(graph, predictions, targets, k, name, dtype)
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 then
    error(name .. " k must be a positive integer", 3)
  end
  local top = tf.top_k(graph, predictions, k, name .. "/top_k", dtype)
  local target_column = tf.reshape(graph, targets, { -1, 1 },
    name .. "/target_column", "int32")
  local matches = Ops.equal(graph, top[2], target_column, name .. "/matches",
    "int32")
  local desc = graph:new_operation("Any", name .. "/correct")
  desc:add_input(matches)
  desc:add_input(tf.constant(graph, { 1 }, name .. "/axis", "int32"))
  desc:set_bool("keep_dims", false)
  desc:set_type("Tidx", "int32")
  return desc:finish()
end

function Metrics.top_k_categorical_accuracy(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "top_k_categorical_accuracy"
  local dtype = options.dtype or "float32"
  local label_class = tf.argmax(graph, labels, 1, name .. "/label_class",
    dtype, "int32")
  local correct = top_k_correct(graph, predictions, label_class,
    options.k or 5, name, dtype)
  return accuracy_reduce(graph, correct, options, name, dtype)
end

Metrics.TopKCategoricalAccuracy = Metrics.top_k_categorical_accuracy

function Metrics.sparse_top_k_categorical_accuracy(graph, predictions, labels,
    options)
  options = options or {}
  local name = options.name or "sparse_top_k_categorical_accuracy"
  local dtype = options.dtype or "float32"
  local labels_int = tf.cast(graph, labels, labels.dtype or "int32", "int32",
    name .. "/labels")
  local correct = top_k_correct(graph, predictions, labels_int,
    options.k or 5, name, dtype)
  return accuracy_reduce(graph, correct, options, name, dtype)
end

Metrics.SparseTopKCategoricalAccuracy =
  Metrics.sparse_top_k_categorical_accuracy

local function confusion_counts(graph, predictions, labels, options, name)
  if options.class_id ~= nil then
    return class_id_counts(graph, predictions, labels, options, name)
  end
  return binary_counts(graph, predictions, labels,
    options.threshold or 0.5, name)
end

function Metrics.true_positives(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "true_positives"
  local tp = confusion_counts(graph, predictions, labels, options, name)
  return tp
end

Metrics.TruePositives = Metrics.true_positives

function Metrics.true_negatives(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "true_negatives"
  local _, _, _, tn = confusion_counts(graph, predictions, labels, options,
    name)
  return tn
end

Metrics.TrueNegatives = Metrics.true_negatives

function Metrics.false_positives(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_positives"
  local _, fp = confusion_counts(graph, predictions, labels, options, name)
  return fp
end

Metrics.FalsePositives = Metrics.false_positives

function Metrics.false_negatives(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_negatives"
  local _, _, fn = confusion_counts(graph, predictions, labels, options,
    name)
  return fn
end

Metrics.FalseNegatives = Metrics.false_negatives

function Metrics.specificity(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "specificity"
  local _, fp, _, tn = confusion_counts(graph, predictions, labels, options,
    name)
  local denominator = tf.add(graph, tn, fp, name .. "/denominator", "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, tn, denominator, name .. "/specificity", "float32")
end

Metrics.Specificity = Metrics.specificity

local function protected_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name .. "/ratio", "float32")
end

function Metrics.true_positive_rate(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "true_positive_rate"
  local tp, _, fn = confusion_counts(graph, predictions, labels, options,
    name)
  return protected_ratio(graph, tp, tf.add(graph, tp, fn,
    name .. "/denominator", "float32"), name)
end

Metrics.TruePositiveRate = Metrics.true_positive_rate

function Metrics.false_positive_rate(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_positive_rate"
  local _, fp, _, tn = confusion_counts(graph, predictions, labels, options,
    name)
  return protected_ratio(graph, fp, tf.add(graph, fp, tn,
    name .. "/denominator", "float32"), name)
end

Metrics.FalsePositiveRate = Metrics.false_positive_rate

function Metrics.false_negative_rate(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_negative_rate"
  local tp, _, fn = confusion_counts(graph, predictions, labels, options,
    name)
  return protected_ratio(graph, fn, tf.add(graph, fn, tp,
    name .. "/denominator", "float32"), name)
end

Metrics.FalseNegativeRate = Metrics.false_negative_rate

function Metrics.negative_predictive_value(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "negative_predictive_value"
  local _, _, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  return protected_ratio(graph, tn, tf.add(graph, tn, fn,
    name .. "/denominator", "float32"), name)
end

Metrics.NegativePredictiveValue = Metrics.negative_predictive_value

function Metrics.balanced_accuracy(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "balanced_accuracy"
  local tp, fp, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  local positive_rate = protected_ratio(graph, tp, tf.add(graph, tp, fn,
    name .. "/positive_denominator", "float32"), name .. "/positive_rate")
  local negative_rate = protected_ratio(graph, tn, tf.add(graph, tn, fp,
    name .. "/negative_denominator", "float32"), name .. "/negative_rate")
  local total = tf.add(graph, positive_rate, negative_rate,
    name .. "/total", "float32")
  return tf.div(graph, total, tf.constant(graph, 2, name .. "/two",
    "float32"), name .. "/balanced_accuracy", "float32")
end

Metrics.BalancedAccuracy = Metrics.balanced_accuracy

local function regression_metric_values(graph, labels, predictions, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  return labels, predictions
end

local function regression_metric_reduce(graph, values, name)
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32")
end

function Metrics.mean_squared_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_squared_error_metric"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local difference = tf.sub(graph, target, output, name .. "/difference",
    "float32")
  return regression_metric_reduce(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), name)
end

Metrics.MeanSquaredError = Metrics.mean_squared_error

function Metrics.mean_absolute_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_absolute_error_metric"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local difference = tf.sub(graph, target, output, name .. "/difference",
    "float32")
  return regression_metric_reduce(graph, tf.abs(graph, difference,
    name .. "/absolute", "float32"), name)
end

Metrics.MeanAbsoluteError = Metrics.mean_absolute_error

function Metrics.mean_absolute_percentage_error(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "mean_absolute_percentage_error_metric"
  local epsilon = options.epsilon or 1e-7
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local difference = tf.abs(graph, tf.sub(graph, target, output,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  local denominator = tf.maximum(graph, tf.abs(graph, target,
    name .. "/target_absolute", "float32"), tf.constant(graph, epsilon,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local relative = tf.div(graph, difference, denominator,
    name .. "/relative", "float32")
  local percentage = tf.mul(graph, relative, tf.constant(graph, 100,
    name .. "/hundred", "float32"), name .. "/percentage", "float32")
  return regression_metric_reduce(graph, percentage, name)
end

Metrics.MeanAbsolutePercentageError = Metrics.mean_absolute_percentage_error

function Metrics.root_mean_squared_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "root_mean_squared_error"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local difference = tf.sub(graph, target, output, name .. "/difference",
    "float32")
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  local mse = regression_metric_reduce(graph, squared, name .. "/mse")
  return tf.sqrt(graph, mse, name .. "/root_mean_squared_error", "float32")
end

Metrics.RootMeanSquaredError = Metrics.root_mean_squared_error

function Metrics.mean_squared_logarithmic_error(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "mean_squared_logarithmic_error_metric"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local target_log = tf.log(graph, tf.add(graph, one, tf.maximum(graph, target,
    zero, name .. "/target_nonnegative", "float32"), name .. "/target_plus_one",
    "float32"), name .. "/target_log", "float32")
  local output_log = tf.log(graph, tf.add(graph, one, tf.maximum(graph, output,
    zero, name .. "/output_nonnegative", "float32"), name .. "/output_plus_one",
    "float32"), name .. "/output_log", "float32")
  local difference = tf.sub(graph, target_log, output_log,
    name .. "/difference", "float32")
  return regression_metric_reduce(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), name)
end

Metrics.MeanSquaredLogarithmicError = Metrics.mean_squared_logarithmic_error

function Metrics.positive_predictive_value(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "positive_predictive_value"
  local tp, fp = confusion_counts(graph, predictions, labels, options, name)
  return protected_ratio(graph, tp, tf.add(graph, tp, fp,
    name .. "/denominator", "float32"), name)
end

Metrics.PositivePredictiveValue = Metrics.positive_predictive_value

function Metrics.false_discovery_rate(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_discovery_rate"
  local tp, fp = confusion_counts(graph, predictions, labels, options, name)
  return protected_ratio(graph, fp, tf.add(graph, fp, tp,
    name .. "/denominator", "float32"), name)
end

Metrics.FalseDiscoveryRate = Metrics.false_discovery_rate

function Metrics.false_omission_rate(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "false_omission_rate"
  local _, _, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  return protected_ratio(graph, fn, tf.add(graph, fn, tn,
    name .. "/denominator", "float32"), name)
end

Metrics.FalseOmissionRate = Metrics.false_omission_rate

function Metrics.prevalence(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "prevalence"
  local tp, fp, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  local positive = tf.add(graph, tp, fn, name .. "/positive", "float32")
  local total = tf.add(graph, positive, tf.add(graph, fp, tn,
    name .. "/negative", "float32"), name .. "/total", "float32")
  return protected_ratio(graph, positive, total, name)
end

Metrics.Prevalence = Metrics.prevalence

function Metrics.accuracy(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "accuracy"
  local tp, fp, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  local correct = tf.add(graph, tp, tn, name .. "/correct", "float32")
  local total = tf.add(graph, correct, tf.add(graph, fp, fn,
    name .. "/incorrect", "float32"), name .. "/total", "float32")
  return protected_ratio(graph, correct, total, name)
end

Metrics.Accuracy = Metrics.accuracy

function Metrics.dice_coefficient(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "dice_coefficient"
  local tp, fp, fn = confusion_counts(graph, predictions, labels, options,
    name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), tp, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, fp, fn,
    name .. "/errors", "float32"), name .. "/denominator", "float32")
  return protected_ratio(graph, numerator, denominator, name)
end

Metrics.DiceCoefficient = Metrics.dice_coefficient

function Metrics.jaccard_index(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "jaccard_index"
  local tp, fp, fn = confusion_counts(graph, predictions, labels, options,
    name)
  local denominator = tf.add(graph, tp, tf.add(graph, fp, fn,
    name .. "/union_errors", "float32"), name .. "/denominator", "float32")
  return protected_ratio(graph, tp, denominator, name)
end

Metrics.JaccardIndex = Metrics.jaccard_index

local function likelihood_rates(graph, predictions, labels, options, name)
  local tp, fp, fn, tn = confusion_counts(graph, predictions, labels, options,
    name)
  local sensitivity = protected_ratio(graph, tp, tf.add(graph, tp, fn,
    name .. "/sensitivity_denominator", "float32"), name .. "/sensitivity")
  local false_positive_rate = protected_ratio(graph, fp, tf.add(graph, fp, tn,
    name .. "/fpr_denominator", "float32"), name .. "/false_positive_rate")
  local false_negative_rate = protected_ratio(graph, fn, tf.add(graph, fn, tp,
    name .. "/fnr_denominator", "float32"), name .. "/false_negative_rate")
  local specificity = protected_ratio(graph, tn, tf.add(graph, tn, fp,
    name .. "/specificity_denominator", "float32"), name .. "/specificity")
  return sensitivity, false_positive_rate, false_negative_rate, specificity
end

function Metrics.positive_likelihood_ratio(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "positive_likelihood_ratio"
  local sensitivity, false_positive_rate = likelihood_rates(graph, predictions,
    labels, options, name)
  return protected_ratio(graph, sensitivity, false_positive_rate, name)
end

Metrics.PositiveLikelihoodRatio = Metrics.positive_likelihood_ratio

function Metrics.negative_likelihood_ratio(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "negative_likelihood_ratio"
  local _, _, false_negative_rate, specificity = likelihood_rates(graph,
    predictions, labels, options, name)
  return protected_ratio(graph, false_negative_rate, specificity, name)
end

Metrics.NegativeLikelihoodRatio = Metrics.negative_likelihood_ratio

function Metrics.diagnostic_odds_ratio(graph, predictions, labels, options)
  options = options or {}
  local name = options.name or "diagnostic_odds_ratio"
  local sensitivity, false_positive_rate, false_negative_rate, specificity =
    likelihood_rates(graph, predictions, labels, options, name)
  local positive = protected_ratio(graph, sensitivity, false_positive_rate,
    name .. "/positive")
  local negative = protected_ratio(graph, false_negative_rate, specificity,
    name .. "/negative")
  return protected_ratio(graph, positive, negative, name)
end

Metrics.DiagnosticOddsRatio = Metrics.diagnostic_odds_ratio

function Metrics.binary_crossentropy(graph, labels, predictions, options)
  return Losses.binary_crossentropy(graph, labels, predictions, options)
end

Metrics.BinaryCrossentropy = Metrics.binary_crossentropy

function Metrics.categorical_crossentropy(graph, labels, predictions, options)
  return Losses.categorical_crossentropy(graph, labels, predictions, options)
end

Metrics.CategoricalCrossentropy = Metrics.categorical_crossentropy

function Metrics.sparse_categorical_crossentropy(graph, labels, predictions,
    options)
  return Losses.sparse_categorical_crossentropy(graph, labels, predictions,
    options)
end

Metrics.SparseCategoricalCrossentropy =
  Metrics.sparse_categorical_crossentropy

function Metrics.kullback_leibler_divergence(graph, labels, predictions,
    options)
  return Losses.kl_divergence(graph, labels, predictions, options)
end

Metrics.KullbackLeiblerDivergence = Metrics.kullback_leibler_divergence

function Metrics.poisson(graph, labels, predictions, options)
  return Losses.poisson(graph, labels, predictions, options)
end

Metrics.Poisson = Metrics.poisson

function Metrics.max_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "max_error"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local absolute = tf.abs(graph, tf.sub(graph, target, output,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_max(graph, Ops.flatten(graph, absolute, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.MaxError = Metrics.max_error

function Metrics.median_absolute_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "median_absolute_error"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape", 3)
  end
  local count = 1
  for _, dimension in ipairs(shape) do count = count * dimension end
  local absolute = tf.abs(graph, tf.sub(graph, target, output,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  local flat = Ops.flatten(graph, absolute, name .. "/flat", "float32")
  local sorted = tf.sort(graph, flat, count, name .. "/sorted", "float32",
    false)
  local index = tf.constant(graph, math.floor((count - 1) / 2),
    name .. "/index", "int32")
  return tf.gather(graph, sorted, index, 0, name, "float32", "int32")
end

Metrics.MedianAbsoluteError = Metrics.median_absolute_error

function Metrics.explained_variance(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "explained_variance"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local flat_target = Ops.flatten(graph, target, name .. "/target_flat",
    "float32")
  local difference = tf.sub(graph, target, output, name .. "/difference",
    "float32")
  local flat_difference = Ops.flatten(graph, difference,
    name .. "/difference_flat", "float32")
  local mean_target = tf.reduce_mean(graph, flat_target, { 0 },
    name .. "/mean_target", "float32", false)
  local mean_difference = tf.reduce_mean(graph, flat_difference, { 0 },
    name .. "/mean_difference", "float32", false)
  local variance_target = tf.reduce_mean(graph, tf.square(graph, tf.sub(graph,
    flat_target, mean_target, name .. "/target_centered", "float32"),
    name .. "/target_squared", "float32"), { 0 }, name .. "/variance_target",
    "float32", false)
  local variance_difference = tf.reduce_mean(graph, tf.square(graph, tf.sub(
    graph, flat_difference, mean_difference, name .. "/difference_centered",
    "float32"), name .. "/difference_squared", "float32"), { 0 },
    name .. "/variance_difference", "float32", false)
  local denominator = tf.maximum(graph, variance_target, tf.constant(graph,
    1e-12, name .. "/epsilon", "float32"), name .. "/safe_variance", "float32")
  local ratio = tf.div(graph, variance_difference, denominator,
    name .. "/ratio", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"), ratio,
    name .. "/explained_variance", "float32")
end

Metrics.ExplainedVariance = Metrics.explained_variance

function Metrics.mean_poisson_deviance(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_poisson_deviance"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local epsilon = tf.constant(graph, options.epsilon or 1e-7,
    name .. "/epsilon", "float32")
  target = tf.maximum(graph, target, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/target_nonnegative", "float32")
  output = tf.maximum(graph, output, epsilon, name .. "/output_positive",
    "float32")
  local ratio = tf.div(graph, target, output, name .. "/ratio", "float32")
  local log_ratio = tf.log(graph, ratio, name .. "/log_ratio", "float32")
  local target_log = tf.mul(graph, target, log_ratio,
    name .. "/target_log", "float32")
  target_log = tf.where(graph, tf.greater(graph, target, tf.constant(graph, 0,
    name .. "/zero_compare", "float32"), name .. "/positive", "float32"),
    target_log, tf.constant(graph, 0, name .. "/zero_log", "float32"),
    name .. "/target_log_zero", "float32")
  local term = tf.add(graph, tf.sub(graph, output, target,
    name .. "/difference", "float32"), target_log, name .. "/term", "float32")
  local mean = tf.reduce_mean(graph, Ops.flatten(graph, term,
    name .. "/flat", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.mul(graph, tf.constant(graph, 2, name .. "/two", "float32"), mean,
    name .. "/deviance", "float32")
end

Metrics.MeanPoissonDeviance = Metrics.mean_poisson_deviance

function Metrics.mean_gamma_deviance(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_gamma_deviance"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local epsilon = tf.constant(graph, options.epsilon or 1e-7,
    name .. "/epsilon", "float32")
  target = tf.maximum(graph, target, epsilon, name .. "/target_positive",
    "float32")
  output = tf.maximum(graph, output, epsilon, name .. "/output_positive",
    "float32")
  local ratio = tf.div(graph, output, target, name .. "/ratio", "float32")
  local inverse = tf.div(graph, target, output, name .. "/inverse", "float32")
  local term = tf.sub(graph, tf.add(graph, tf.log(graph, ratio,
    name .. "/log_ratio", "float32"), inverse, name .. "/sum", "float32"),
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/term",
    "float32")
  local mean = tf.reduce_mean(graph, Ops.flatten(graph, term,
    name .. "/flat", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.mul(graph, tf.constant(graph, 2, name .. "/two", "float32"), mean,
    name .. "/deviance", "float32")
end

Metrics.MeanGammaDeviance = Metrics.mean_gamma_deviance

function Metrics.mse(graph, labels, predictions, options)
  return Image.mse(graph, labels, predictions, options)
end

Metrics.MSE = Metrics.mse

function Metrics.psnr(graph, labels, predictions, options)
  return Image.psnr(graph, labels, predictions, options)
end

Metrics.PSNR = Metrics.psnr

function Metrics.ssim(graph, labels, predictions, options)
  return Image.ssim(graph, labels, predictions, options)
end

Metrics.SSIM = Metrics.ssim

function Metrics.uqi(graph, labels, predictions, options)
  return Image.uqi(graph, labels, predictions, options)
end

Metrics.UQI = Metrics.uqi

function Metrics.ncc(graph, labels, predictions, options)
  return Image.ncc(graph, labels, predictions, options)
end

Metrics.NCC = Metrics.ncc

function Metrics.concordance_correlation(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "concordance_correlation"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local flat_target = Ops.flatten(graph, target, name .. "/target_flat",
    "float32")
  local flat_output = Ops.flatten(graph, output, name .. "/output_flat",
    "float32")
  local mean_target = tf.reduce_mean(graph, flat_target, { 0 },
    name .. "/mean_target", "float32", false)
  local mean_output = tf.reduce_mean(graph, flat_output, { 0 },
    name .. "/mean_output", "float32", false)
  local centered_target = tf.sub(graph, flat_target, mean_target,
    name .. "/target_centered", "float32")
  local centered_output = tf.sub(graph, flat_output, mean_output,
    name .. "/output_centered", "float32")
  local variance_target = tf.reduce_mean(graph, tf.square(graph,
    centered_target, name .. "/target_squared", "float32"), { 0 },
    name .. "/variance_target", "float32", false)
  local variance_output = tf.reduce_mean(graph, tf.square(graph,
    centered_output, name .. "/output_squared", "float32"), { 0 },
    name .. "/variance_output", "float32", false)
  local covariance = tf.reduce_mean(graph, tf.mul(graph, centered_target,
    centered_output, name .. "/covariance_product", "float32"), { 0 },
    name .. "/covariance", "float32", false)
  local numerator = tf.mul(graph, tf.constant(graph, 2,
    name .. "/two", "float32"), covariance, name .. "/numerator", "float32")
  local mean_difference = tf.square(graph, tf.sub(graph, mean_target,
    mean_output, name .. "/mean_difference", "float32"),
    name .. "/mean_difference_squared", "float32")
  local denominator = tf.add(graph, tf.add(graph, variance_target,
    variance_output, name .. "/variances", "float32"), mean_difference,
    name .. "/denominator", "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.ConcordanceCorrelation = Metrics.concordance_correlation

function Metrics.adjusted_r_square(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "adjusted_r_square"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape", 3)
  end
  local count = 1
  for _, dimension in ipairs(shape) do count = count * dimension end
  local features = options.num_features or 1
  if type(features) ~= "number" or features % 1 ~= 0 or features < 0 or
      features >= count - 1 then
    error(name .. " num_features must be a non-negative integer below n - 1", 3)
  end
  local flat_target = Ops.flatten(graph, target, name .. "/target_flat",
    "float32")
  local flat_output = Ops.flatten(graph, output, name .. "/output_flat",
    "float32")
  local mean_target = tf.reduce_mean(graph, flat_target, { 0 },
    name .. "/mean_target", "float32", false)
  local residual = tf.reduce_sum(graph, tf.square(graph, tf.sub(graph,
    flat_target, flat_output, name .. "/residual", "float32"),
    name .. "/residual_squared", "float32"), { 0 }, name .. "/rss", "float32",
    false)
  local total = tf.reduce_sum(graph, tf.square(graph, tf.sub(graph,
    flat_target, mean_target, name .. "/target_centered", "float32"),
    name .. "/target_squared", "float32"), { 0 }, name .. "/tss", "float32",
    false)
  total = tf.maximum(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_total", "float32")
  local r_square = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.div(graph, residual, total, name .. "/ratio", "float32"),
    name .. "/r_square", "float32")
  local factor = (count - 1) / (count - features - 1)
  local adjustment = tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_adjust", "float32"), r_square, name .. "/one_minus",
    "float32"), tf.constant(graph, factor, name .. "/factor", "float32"),
    name .. "/adjustment", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one_result", "float32"),
    adjustment, name, "float32")
end

Metrics.AdjustedRSquare = Metrics.adjusted_r_square

function Metrics.symmetric_mean_absolute_percentage_error(graph, labels,
    predictions, options)
  options = options or {}
  local name = options.name or "symmetric_mean_absolute_percentage_error"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local absolute = tf.abs(graph, tf.sub(graph, target, output,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, target,
    name .. "/target_absolute", "float32"), tf.abs(graph, output,
    name .. "/output_absolute", "float32"), name .. "/denominator", "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  local values = tf.div(graph, tf.mul(graph, tf.constant(graph, 2,
    name .. "/two", "float32"), absolute, name .. "/numerator", "float32"),
    denominator, name .. "/values", "float32")
  return regression_metric_reduce(graph, values, name)
end

Metrics.SymmetricMeanAbsolutePercentageError =
  Metrics.symmetric_mean_absolute_percentage_error

function Metrics.median_absolute_percentage_error(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "median_absolute_percentage_error"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape", 3)
  end
  local count = 1
  for _, dimension in ipairs(shape) do count = count * dimension end
  local absolute = tf.abs(graph, tf.sub(graph, target, output,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  local denominator = tf.maximum(graph, tf.abs(graph, target,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_target", "float32")
  local values = tf.div(graph, absolute, denominator, name .. "/values",
    "float32")
  local flat = Ops.flatten(graph, values, name .. "/flat", "float32")
  local sorted = tf.sort(graph, flat, count, name .. "/sorted", "float32",
    false)
  local index = tf.constant(graph, math.floor((count - 1) / 2),
    name .. "/index", "int32")
  return tf.gather(graph, sorted, index, 0, name, "float32", "int32")
end

Metrics.MedianAbsolutePercentageError =
  Metrics.median_absolute_percentage_error

function Metrics.kendall_tau(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "kendall_tau"
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape", 3)
  end
  local count = 1
  for _, dimension in ipairs(shape) do count = count * dimension end
  if count < 2 then error(name .. " requires at least two elements", 3) end
  local flat_target = Ops.flatten(graph, target, name .. "/target_flat",
    "float32")
  local flat_output = Ops.flatten(graph, output, name .. "/output_flat",
    "float32")
  local column_target = tf.reshape(graph, flat_target, { count, 1 },
    name .. "/target_column", "float32")
  local row_target = tf.reshape(graph, flat_target, { 1, count },
    name .. "/target_row", "float32")
  local column_output = tf.reshape(graph, flat_output, { count, 1 },
    name .. "/output_column", "float32")
  local row_output = tf.reshape(graph, flat_output, { 1, count },
    name .. "/output_row", "float32")
  local sign_target = tf.sign(graph, tf.sub(graph, column_target, row_target,
    name .. "/target_difference", "float32"), name .. "/target_sign", "float32")
  local sign_output = tf.sign(graph, tf.sub(graph, column_output, row_output,
    name .. "/output_difference", "float32"), name .. "/output_sign", "float32")
  local numerator = tf.reduce_sum(graph, tf.mul(graph, sign_target,
    sign_output, name .. "/products", "float32"), { 0, 1 }, name .. "/numerator",
    "float32", false)
  local ties_target = tf.reduce_sum(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_target", "float32"), tf.abs(graph, sign_target,
    name .. "/target_absolute", "float32"), name .. "/target_ties", "float32"),
    { 0, 1 }, name .. "/ties_target", "float32", false)
  ties_target = tf.sub(graph, ties_target, tf.constant(graph, count,
    name .. "/diagonal_target", "float32"), name .. "/ties_target_offdiag",
    "float32")
  local ties_output = tf.reduce_sum(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_output", "float32"), tf.abs(graph, sign_output,
    name .. "/output_absolute", "float32"), name .. "/output_ties", "float32"),
    { 0, 1 }, name .. "/ties_output", "float32", false)
  ties_output = tf.sub(graph, ties_output, tf.constant(graph, count,
    name .. "/diagonal_output", "float32"), name .. "/ties_output_offdiag",
    "float32")
  local total = count * (count - 1)
  local denominator = tf.sqrt(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, total, name .. "/total", "float32"), ties_target,
    name .. "/pairs_target", "float32"), tf.sub(graph, tf.constant(graph, total,
    name .. "/total_second", "float32"), ties_output, name .. "/pairs_output",
    "float32"), name .. "/pair_product", "float32"), name .. "/denominator",
    "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.KendallTau = Metrics.kendall_tau

local function multilabel_values(graph, labels, predictions, options, name)
  local threshold = options.threshold or 0.5
  local label_values = tf.cast(graph, labels, labels.dtype or "float32",
    "float32", name .. "/labels")
  local prediction_values = tf.cast(graph, predictions,
    predictions.dtype or "float32", "float32", name .. "/predictions")
  local label_bool = tf.greater(graph, label_values, tf.constant(graph,
    threshold, name .. "/label_threshold", "float32"), name .. "/label_bool",
    "float32")
  local prediction_bool = tf.greater(graph, prediction_values,
    tf.constant(graph, threshold, name .. "/prediction_threshold", "float32"),
    name .. "/prediction_bool", "float32")
  local label_float = tf.cast(graph, label_bool, "bool", "float32",
    name .. "/label_float")
  local prediction_float = tf.cast(graph, prediction_bool, "bool", "float32",
    name .. "/prediction_float")
  return label_bool, prediction_bool, label_float, prediction_float
end

local function multilabel_counts(graph, label_float, prediction_float, name)
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, label_float,
    prediction_float, name .. "/true_positive_product", "float32"), { 0 },
    name .. "/true_positive", "float32", false)
  local predicted = tf.reduce_sum(graph, prediction_float, { 0 },
    name .. "/predicted", "float32", false)
  local actual = tf.reduce_sum(graph, label_float, { 0 }, name .. "/actual",
    "float32", false)
  local false_positive = tf.sub(graph, predicted, true_positive,
    name .. "/false_positive", "float32")
  local false_negative = tf.sub(graph, actual, true_positive,
    name .. "/false_negative", "float32")
  return true_positive, false_positive, false_negative
end

local function safe_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Metrics.multilabel_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_accuracy"
  local label_bool, prediction_bool = multilabel_values(graph, labels,
    predictions, options, name)
  local equal = tf.cast(graph, tf.equal(graph, label_bool, prediction_bool,
    name .. "/equal", "bool"), "bool", "float32", name .. "/equal_float")
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input shape", 3)
  end
  local per_sample = tf.reduce_min(graph, equal, { 1 }, name .. "/per_sample",
    "float32", false)
  return tf.reduce_mean(graph, per_sample, { 0 }, name, "float32", false)
end

Metrics.MultilabelAccuracy = Metrics.multilabel_accuracy

function Metrics.multilabel_precision(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_precision"
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, false_positive = multilabel_counts(graph, label_float,
    prediction_float, name)
  local precision = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
    false_positive, name .. "/predicted_positive", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, precision, { 0 }, name, "float32", false)
end

Metrics.MultilabelPrecision = Metrics.multilabel_precision

function Metrics.multilabel_recall(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_recall"
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, _, false_negative = multilabel_counts(graph,
    label_float, prediction_float, name)
  local recall = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
    false_negative, name .. "/actual_positive", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.MultilabelRecall = Metrics.multilabel_recall

function Metrics.multilabel_f1(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_f1"
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, false_positive, false_negative = multilabel_counts(graph,
    label_float, prediction_float, name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), true_positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/denominator",
    "float32")
  local f1 = safe_ratio(graph, numerator, denominator, name .. "/per_class")
  return tf.reduce_mean(graph, f1, { 0 }, name, "float32", false)
end

Metrics.MultilabelF1 = Metrics.multilabel_f1

function Metrics.multilabel_jaccard(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_jaccard"
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, false_positive, false_negative = multilabel_counts(graph,
    label_float, prediction_float, name)
  local denominator = tf.add(graph, true_positive, tf.add(graph,
    false_positive, false_negative, name .. "/errors", "float32"),
    name .. "/denominator", "float32")
  local jaccard = safe_ratio(graph, true_positive, denominator,
    name .. "/per_class")
  return tf.reduce_mean(graph, jaccard, { 0 }, name, "float32", false)
end

Metrics.MultilabelJaccard = Metrics.multilabel_jaccard

local function ranking_inputs(graph, labels, scores, k, name, options)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  if type(k) ~= "number" or k % 1 ~= 0 or k < 1 or k > shape[2] then
    error(name .. " k must be an integer in [1, num_items]", 3)
  end
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  scores = tf.cast(graph, scores, scores.dtype or "float32", "float32",
    name .. "/scores")
  local top = tf.top_k(graph, scores, k, name .. "/top_k", "float32", true)
  local indices = top[2]
  local batch = {}
  for row = 1, shape[1] do
    batch[row] = {}
    for column = 1, k do batch[row][column] = row - 1 end
  end
  local batch_values = tf.constant(graph, batch, name .. "/batch", "int32")
  local gathered = tf.stack(graph, { batch_values, indices }, 2,
    name .. "/indices", "int32")
  local relevance = tf.gather_nd(graph, labels, gathered, name .. "/relevance",
    "float32", "int32")
  return relevance, labels, shape, k
end

function Metrics.precision_at_k(graph, labels, scores, k, options)
  options = options or {}
  local name = options.name or "precision_at_k"
  local relevance = ranking_inputs(graph, labels, scores, k, name, options)
  local total = tf.reduce_sum(graph, relevance, { 1 }, name .. "/hits",
    "float32", false)
  local values = tf.div(graph, total, tf.constant(graph, k, name .. "/k",
    "float32"), name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.PrecisionAtK = Metrics.precision_at_k

function Metrics.recall_at_k(graph, labels, scores, k, options)
  options = options or {}
  local name = options.name or "recall_at_k"
  local relevance, all_labels = ranking_inputs(graph, labels, scores, k, name,
    options)
  local hits = tf.reduce_sum(graph, relevance, { 1 }, name .. "/hits",
    "float32", false)
  local totals = tf.reduce_sum(graph, all_labels, { 1 }, name .. "/totals",
    "float32", false)
  totals = tf.maximum(graph, totals, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_totals", "float32")
  local values = tf.div(graph, hits, totals, name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.RecallAtK = Metrics.recall_at_k

function Metrics.hit_rate_at_k(graph, labels, scores, k, options)
  options = options or {}
  local name = options.name or "hit_rate_at_k"
  local relevance = ranking_inputs(graph, labels, scores, k, name, options)
  local maximum = tf.reduce_max(graph, relevance, { 1 }, name .. "/maximum",
    "float32", false)
  local hits = tf.cast(graph, tf.greater(graph, maximum, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/positive", "float32"), "bool",
    "float32", name .. "/hits")
  return tf.reduce_mean(graph, hits, { 0 }, name, "float32", false)
end

Metrics.HitRateAtK = Metrics.hit_rate_at_k

function Metrics.average_precision(graph, labels, scores, k, options)
  options = options or {}
  local name = options.name or "average_precision"
  local relevance, all_labels, shape = ranking_inputs(graph, labels, scores, k,
    name, options)
  local cumulative = tf.zeros(graph, { shape[1] },
    name .. "/initial_cumulative", "float32")
  local average = tf.zeros(graph, { shape[1] }, name .. "/initial_average",
    "float32")
  for index = 1, k do
    local column = tf.reshape(graph, tf.slice(graph, relevance,
      { 0, index - 1 }, { shape[1], 1 }, name .. "/column_" .. index,
      "float32"), { shape[1] }, name .. "/column_vector_" .. index, "float32")
    cumulative = tf.add(graph, cumulative, column,
      name .. "/cumulative_" .. index, "float32")
    local precision = tf.div(graph, cumulative, tf.constant(graph, index,
      name .. "/index_" .. index, "float32"), name .. "/precision_" .. index,
      "float32")
    average = tf.add(graph, average, tf.mul(graph, precision, column,
      name .. "/weighted_" .. index, "float32"), name .. "/average_" .. index,
      "float32")
  end
  local totals = tf.reduce_sum(graph, all_labels, { 1 }, name .. "/totals",
    "float32", false)
  totals = tf.maximum(graph, totals, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_totals", "float32")
  local values = tf.div(graph, average, totals, name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.AveragePrecision = Metrics.average_precision

function Metrics.mean_reciprocal_rank(graph, labels, scores, k, options)
  options = options or {}
  local name = options.name or "mean_reciprocal_rank"
  local relevance = ranking_inputs(graph, labels, scores, k, name, options)
  local maximum = tf.reduce_max(graph, relevance, { 1 }, name .. "/maximum",
    "float32", false)
  local positions = tf.argmax(graph, relevance, 1, name .. "/positions",
    "float32", "int32")
  local reciprocal = tf.div(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.cast(graph, tf.add(graph, positions, tf.constant(graph, 1,
    name .. "/one_position", "int32"), name .. "/rank", "int32"), "int32",
    "float32", name .. "/rank_float"), name .. "/reciprocal", "float32")
  reciprocal = tf.where(graph, tf.greater(graph, maximum, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/positive", "float32"), reciprocal,
    tf.constant(graph, 0, name .. "/zero_reciprocal", "float32"),
    name .. "/masked_reciprocal", "float32")
  return tf.reduce_mean(graph, reciprocal, { 0 }, name, "float32", false)
end

Metrics.MeanReciprocalRank = Metrics.mean_reciprocal_rank

local function binary_probabilities(graph, labels, predictions, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  return Ops.flatten(graph, labels, name .. "/labels_flat", "float32"),
    Ops.flatten(graph, predictions, name .. "/predictions_flat", "float32")
end

function Metrics.brier_score(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "brier_score"
  local target, probability = binary_probabilities(graph, labels, predictions,
    name)
  local difference = tf.sub(graph, probability, target,
    name .. "/difference", "float32")
  local values = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.BrierScore = Metrics.brier_score

function Metrics.negative_log_likelihood(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "negative_log_likelihood"
  local target, probability = binary_probabilities(graph, labels, predictions,
    name)
  probability = tf.clip_by_value(graph, probability, 1e-7, 1 - 1e-7,
    name .. "/clipped", "float32")
  local one_minus = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), probability, name .. "/one_minus", "float32")
  local positive = tf.mul(graph, target, tf.log(graph, probability,
    name .. "/log_probability", "float32"), name .. "/positive", "float32")
  local negative = tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_negative", "float32"), target, name .. "/one_minus_target",
    "float32"), tf.log(graph, one_minus, name .. "/log_one_minus", "float32"),
    name .. "/negative", "float32")
  local values = tf.mul(graph, tf.add(graph, positive, negative,
    name .. "/log_likelihood", "float32"), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name .. "/values", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.NegativeLogLikelihood = Metrics.negative_log_likelihood

local function calibration_curve_values(graph, labels, predictions, bins, name)
  local target, probability = binary_probabilities(graph, labels, predictions,
    name)
  if type(bins) ~= "number" or bins % 1 ~= 0 or bins < 1 then
    error(name .. " bins must be a positive integer", 3)
  end
  local confidence, accuracy, counts = {}, {}, {}
  for index = 1, bins do
    local lower = (index - 1) / bins
    local upper = index / bins
    local lower_mask = tf.cast(graph, tf.greater_equal(graph, probability,
      tf.constant(graph, lower, name .. "/lower_" .. index, "float32"),
      name .. "/lower_mask_" .. index, "float32"), "bool", "float32",
      name .. "/lower_mask_float_" .. index)
    local upper_mask
    if index == bins then
      upper_mask = tf.cast(graph, tf.less_equal(graph, probability,
        tf.constant(graph, 1, name .. "/upper_one", "float32"),
        name .. "/upper_mask_" .. index, "float32"), "bool", "float32",
        name .. "/upper_mask_float_" .. index)
    else
      upper_mask = tf.cast(graph, tf.less(graph, probability,
        tf.constant(graph, upper, name .. "/upper_" .. index, "float32"),
        name .. "/upper_mask_" .. index, "float32"), "bool", "float32",
        name .. "/upper_mask_float_" .. index)
    end
    local mask = tf.mul(graph, lower_mask, upper_mask,
      name .. "/mask_" .. index, "float32")
    local count = tf.reduce_sum(graph, mask, { 0 },
      name .. "/count_" .. index, "float32", false)
    local safe_count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
      name .. "/epsilon_" .. index, "float32"), name .. "/safe_count_" .. index,
      "float32")
    confidence[index] = tf.div(graph, tf.reduce_sum(graph, tf.mul(graph,
      probability, mask, name .. "/confidence_product_" .. index, "float32"),
      { 0 }, name .. "/confidence_sum_" .. index, "float32", false),
      safe_count, name .. "/confidence_" .. index, "float32")
    accuracy[index] = tf.div(graph, tf.reduce_sum(graph, tf.mul(graph, target,
      mask, name .. "/accuracy_product_" .. index, "float32"), { 0 },
      name .. "/accuracy_sum_" .. index, "float32", false), safe_count,
      name .. "/accuracy_" .. index, "float32")
    counts[index] = count
  end
  return tf.stack(graph, confidence, 0, name .. "/confidence", "float32"),
    tf.stack(graph, accuracy, 0, name .. "/accuracy", "float32"),
    tf.stack(graph, counts, 0, name .. "/counts", "float32")
end

function Metrics.expected_calibration_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "expected_calibration_error"
  local bins = options.bins or 10
  local confidence, accuracy, counts = calibration_curve_values(graph, labels,
    predictions, bins, name)
  local total = tf.reduce_sum(graph, counts, { 0 }, name .. "/total", "float32",
    false)
  total = tf.maximum(graph, total, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_total", "float32")
  local gaps = tf.abs(graph, tf.sub(graph, accuracy, confidence,
    name .. "/gaps", "float32"), name .. "/absolute_gaps", "float32")
  local weighted = tf.mul(graph, counts, tf.div(graph, gaps, total,
    name .. "/normalized_gaps", "float32"), name .. "/weighted", "float32")
  return tf.reduce_sum(graph, weighted, { 0 }, name, "float32", false)
end

Metrics.ExpectedCalibrationError = Metrics.expected_calibration_error

function Metrics.maximum_calibration_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "maximum_calibration_error"
  local bins = options.bins or 10
  local confidence, accuracy = calibration_curve_values(graph, labels,
    predictions, bins, name)
  local gaps = tf.abs(graph, tf.sub(graph, accuracy, confidence,
    name .. "/gaps", "float32"), name .. "/absolute_gaps", "float32")
  return tf.reduce_max(graph, gaps, { 0 }, name, "float32", false)
end

Metrics.MaximumCalibrationError = Metrics.maximum_calibration_error

function Metrics.calibration_curve(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "calibration_curve"
  local bins = options.bins or 10
  local confidence, accuracy, counts = calibration_curve_values(graph, labels,
    predictions, bins, name)
  return { confidence = confidence, accuracy = accuracy, counts = counts,
    bins = bins }
end

Metrics.CalibrationCurve = Metrics.calibration_curve

local function segmentation_counts(graph, labels, predictions, options, name)
  local classes = options.num_classes
  if type(classes) ~= "number" or classes % 1 ~= 0 or classes < 1 then
    error(name .. " requires a positive num_classes", 3)
  end
  labels = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/labels_flat")
  predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, predictions,
    predictions.dtype or "int32", "int32", name .. "/predictions_int"),
    name .. "/predictions", "int32"), "int32", "int32",
    name .. "/predictions_flat")
  local true_positive, false_positive, false_negative, true_negative = {}, {}, {}, {}
  for index = 1, classes do
    local label_mask = tf.cast(graph, tf.equal(graph, labels, tf.constant(graph,
      index - 1, name .. "/class_" .. index, "int32"),
      name .. "/label_mask_" .. index, "int32"), "bool", "float32",
      name .. "/label_float_" .. index)
    local prediction_mask = tf.cast(graph, tf.equal(graph, predictions,
      tf.constant(graph, index - 1, name .. "/prediction_class_" .. index,
        "int32"), name .. "/prediction_mask_" .. index, "int32"), "bool",
      "float32", name .. "/prediction_float_" .. index)
    local label_negative = tf.sub(graph, tf.constant(graph, 1,
      name .. "/one_label_" .. index, "float32"), label_mask,
      name .. "/label_negative_" .. index, "float32")
    local prediction_negative = tf.sub(graph, tf.constant(graph, 1,
      name .. "/one_prediction_" .. index, "float32"), prediction_mask,
      name .. "/prediction_negative_" .. index, "float32")
    true_positive[index] = tf.reduce_sum(graph, tf.mul(graph, label_mask,
      prediction_mask, name .. "/true_positive_product_" .. index, "float32"),
      { 0 }, name .. "/true_positive_" .. index, "float32", false)
    false_positive[index] = tf.reduce_sum(graph, tf.mul(graph, label_negative,
      prediction_mask, name .. "/false_positive_product_" .. index, "float32"),
      { 0 }, name .. "/false_positive_" .. index, "float32", false)
    false_negative[index] = tf.reduce_sum(graph, tf.mul(graph, label_mask,
      prediction_negative, name .. "/false_negative_product_" .. index,
      "float32"), { 0 }, name .. "/false_negative_" .. index, "float32", false)
    true_negative[index] = tf.reduce_sum(graph, tf.mul(graph, label_negative,
      prediction_negative, name .. "/true_negative_product_" .. index,
      "float32"), { 0 }, name .. "/true_negative_" .. index, "float32", false)
  end
  return {
    true_positive = tf.stack(graph, true_positive, 0,
      name .. "/true_positive", "float32"),
    false_positive = tf.stack(graph, false_positive, 0,
      name .. "/false_positive", "float32"),
    false_negative = tf.stack(graph, false_negative, 0,
      name .. "/false_negative", "float32"),
    true_negative = tf.stack(graph, true_negative, 0,
      name .. "/true_negative", "float32"),
  }
end

local function safe_segmentation_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Metrics.pixel_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "pixel_accuracy"
  local counts = segmentation_counts(graph, labels, predictions, options, name)
  local total_correct = tf.reduce_sum(graph, counts.true_positive, { 0 },
    name .. "/correct", "float32", false)
  local total = tf.add(graph, total_correct, tf.reduce_sum(graph,
    counts.false_negative, { 0 }, name .. "/missed", "float32", false),
    name .. "/total", "float32")
  return safe_segmentation_ratio(graph, total_correct, total, name .. "/output")
end

Metrics.PixelAccuracy = Metrics.pixel_accuracy

function Metrics.mean_pixel_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_pixel_accuracy"
  local counts = segmentation_counts(graph, labels, predictions, options, name)
  local actual = tf.add(graph, counts.true_positive, counts.false_negative,
    name .. "/actual", "float32")
  local per_class = safe_segmentation_ratio(graph, counts.true_positive, actual,
    name .. "/per_class")
  return tf.reduce_mean(graph, per_class, { 0 }, name .. "/output", "float32",
    false)
end

Metrics.MeanPixelAccuracy = Metrics.mean_pixel_accuracy

function Metrics.mean_dice(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_dice"
  local counts = segmentation_counts(graph, labels, predictions, options, name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), counts.true_positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph,
    counts.false_positive, counts.false_negative, name .. "/errors", "float32"),
    name .. "/denominator", "float32")
  local per_class = safe_segmentation_ratio(graph, numerator, denominator,
    name .. "/per_class")
  return tf.reduce_mean(graph, per_class, { 0 }, name .. "/output", "float32",
    false)
end

Metrics.MeanDice = Metrics.mean_dice

function Metrics.frequency_weighted_iou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "frequency_weighted_iou"
  local counts = segmentation_counts(graph, labels, predictions, options, name)
  local union = tf.add(graph, counts.true_positive, tf.add(graph,
    counts.false_positive, counts.false_negative, name .. "/union_errors",
    "float32"), name .. "/union", "float32")
  local iou = safe_segmentation_ratio(graph, counts.true_positive, union,
    name .. "/per_class")
  local actual = tf.add(graph, counts.true_positive, counts.false_negative,
    name .. "/actual", "float32")
  local weighted = tf.reduce_sum(graph, tf.mul(graph, actual, iou,
    name .. "/weighted", "float32"), { 0 }, name .. "/weighted_sum", "float32",
    false)
  local total = tf.reduce_sum(graph, actual, { 0 }, name .. "/total", "float32",
    false)
  return safe_segmentation_ratio(graph, weighted, total, name .. "/output")
end

Metrics.FrequencyWeightedIOU = Metrics.frequency_weighted_iou

function Metrics.mean_specificity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "mean_specificity"
  local counts = segmentation_counts(graph, labels, predictions, options, name)
  local negative = tf.add(graph, counts.true_negative,
    counts.false_positive, name .. "/negative", "float32")
  local per_class = safe_segmentation_ratio(graph, counts.true_negative,
    negative, name .. "/per_class")
  return tf.reduce_mean(graph, per_class, { 0 }, name .. "/output", "float32",
    false)
end

Metrics.MeanSpecificity = Metrics.mean_specificity

local function token_values(graph, labels, predictions, options, name)
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or (#shape ~= 2 and #shape ~= 3) then
    error(name .. " requires a rank-2 or rank-3 input_shape", 3)
  end
  local classes = shape[#shape]
  local logits = tf.reshape(graph, predictions, { -1, classes },
    name .. "/logits", predictions.dtype or "float32")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  return logits, targets, shape, classes
end

function Metrics.token_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "token_accuracy"
  local logits, targets = token_values(graph, labels, predictions, options,
    name)
  local predicted = tf.argmax(graph, logits, 1, name .. "/predicted",
    "float32", "int32")
  local correct = tf.cast(graph, tf.equal(graph, predicted, targets,
    name .. "/correct", "int32"), "bool", "float32", name .. "/correct_float")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.TokenAccuracy = Metrics.token_accuracy

function Metrics.sequence_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "sequence_accuracy"
  local logits, targets, shape = token_values(graph, labels, predictions,
    options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input_shape", 3)
  end
  local predicted = tf.argmax(graph, logits, 1, name .. "/predicted",
    "float32", "int32")
  local correct = tf.cast(graph, tf.equal(graph, predicted, targets,
    name .. "/correct", "int32"), "bool", "float32", name .. "/correct_float")
  correct = tf.reshape(graph, correct, { shape[1], shape[2] },
    name .. "/correct_steps", "float32")
  local per_sequence = tf.reduce_min(graph, correct, { 1 },
    name .. "/per_sequence", "float32", false)
  return tf.reduce_mean(graph, per_sequence, { 0 }, name, "float32", false)
end

Metrics.SequenceAccuracy = Metrics.sequence_accuracy

function Metrics.masked_token_accuracy(graph, labels, predictions, mask, options)
  options = options or {}
  local name = options.name or "masked_token_accuracy"
  local logits, targets = token_values(graph, labels, predictions, options,
    name)
  local mask_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, mask,
    mask.dtype or "bool", "bool", name .. "/mask_bool"), name .. "/mask",
    "bool"), "bool", "float32", name .. "/mask_float")
  local predicted = tf.argmax(graph, logits, 1, name .. "/predicted",
    "float32", "int32")
  local correct = tf.cast(graph, tf.equal(graph, predicted, targets,
    name .. "/correct", "int32"), "bool", "float32", name .. "/correct_float")
  local numerator = tf.reduce_sum(graph, tf.mul(graph, correct, mask_values,
    name .. "/correct_masked", "float32"), { 0 }, name .. "/numerator",
    "float32", false)
  local denominator = tf.reduce_sum(graph, mask_values, { 0 },
    name .. "/denominator", "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.MaskedTokenAccuracy = Metrics.masked_token_accuracy

function Metrics.balanced_token_accuracy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "balanced_token_accuracy"
  local classes = options.num_classes
  if type(classes) ~= "number" or classes % 1 ~= 0 or classes < 1 then
    error(name .. " requires a positive num_classes", 3)
  end
  local logits, targets = token_values(graph, labels, predictions, options,
    name)
  local predicted = tf.argmax(graph, logits, 1, name .. "/predicted",
    "float32", "int32")
  local recalls = {}
  for index = 1, classes do
    local target_mask = tf.cast(graph, tf.equal(graph, targets,
      tf.constant(graph, index - 1, name .. "/class_" .. index, "int32"),
      name .. "/target_mask_" .. index, "int32"), "bool", "float32",
      name .. "/target_float_" .. index)
    local predicted_mask = tf.cast(graph, tf.equal(graph, predicted,
      tf.constant(graph, index - 1, name .. "/predicted_class_" .. index,
        "int32"), name .. "/predicted_mask_" .. index, "int32"), "bool",
      "float32", name .. "/predicted_float_" .. index)
    local correct = tf.reduce_sum(graph, tf.mul(graph, target_mask,
      predicted_mask, name .. "/correct_product_" .. index, "float32"), { 0 },
      name .. "/correct_" .. index, "float32", false)
    local actual = tf.reduce_sum(graph, target_mask, { 0 },
      name .. "/actual_" .. index, "float32", false)
    actual = tf.maximum(graph, actual, tf.constant(graph, 1e-12,
      name .. "/epsilon_" .. index, "float32"), name .. "/safe_actual_" .. index,
      "float32")
    recalls[index] = tf.div(graph, correct, actual,
      name .. "/recall_" .. index, "float32")
  end
  local per_class = tf.stack(graph, recalls, 0, name .. "/per_class",
    "float32")
  return tf.reduce_mean(graph, per_class, { 0 }, name, "float32", false)
end

Metrics.BalancedTokenAccuracy = Metrics.balanced_token_accuracy

function Metrics.top_k_token_accuracy(graph, labels, predictions, k, options)
  options = options or {}
  local name = options.name or "top_k_token_accuracy"
  local logits, targets = token_values(graph, labels, predictions, options,
    name)
  local correct = tf.in_top_k(graph, logits, targets, k,
    name .. "/in_top_k", "int32")
  local values = tf.cast(graph, correct, "bool", "float32",
    name .. "/correct_float")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.TopKTokenAccuracy = Metrics.top_k_token_accuracy

local function sparse_cross_entropy_values(graph, labels, predictions, options,
    name)
  local shape = options.input_shape or predictions.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input_shape", 3)
  end
  local batch = shape[1]
  local logits = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/logits")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local log_probabilities = tf.nn.log_softmax(graph, logits,
    name .. "/log_probabilities", "float32")
  local batch_values = {}
  for index = 1, batch do batch_values[index] = index - 1 end
  local batch_indices = tf.expand_dims(graph, tf.constant(graph, batch_values,
    name .. "/batch", "int32"), 1, name .. "/batch_expanded", "int32")
  local indices = tf.concat(graph, { batch_indices, tf.expand_dims(graph,
    targets, 1, name .. "/targets_expanded", "int32") }, 1,
    name .. "/indices", "int32")
  local selected = tf.gather_nd(graph, log_probabilities, indices,
    name .. "/selected", "float32", "int32")
  selected = tf.reshape(graph, selected, { batch }, name .. "/selected_flat",
    "float32")
  return tf.mul(graph, selected, tf.constant(graph, -1, name .. "/minus_one",
    "float32"), name .. "/values", "float32")
end

function Metrics.cross_entropy(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "cross_entropy"
  local values = sparse_cross_entropy_values(graph, labels, predictions,
    options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CrossEntropy = Metrics.cross_entropy

function Metrics.perplexity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "perplexity"
  local values = sparse_cross_entropy_values(graph, labels, predictions,
    options, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean", "float32",
    false)
  return tf.exp(graph, mean, name, "float32")
end

Metrics.Perplexity = Metrics.perplexity

function Metrics.bits_per_token(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "bits_per_token"
  local values = sparse_cross_entropy_values(graph, labels, predictions,
    options, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean", "float32",
    false)
  return tf.div(graph, mean, tf.constant(graph, math.log(2),
    name .. "/log_two", "float32"), name, "float32")
end

Metrics.BitsPerToken = Metrics.bits_per_token

local function sparse_sequence(graph, input, shape, name)
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 shape", 3)
  end
  local indices = {}
  for batch = 1, shape[1] do
    for step = 1, shape[2] do
      indices[#indices + 1] = { batch - 1, step - 1 }
    end
  end
  return tf.constant(graph, indices, name .. "/indices", "int64"),
    tf.reshape(graph, input, { -1 }, name .. "/values", "int32"),
    tf.constant(graph, shape, name .. "/shape", "int64")
end

local function edit_distance_values(graph, hypothesis, truth, options, name)
  local shape = options.input_shape or hypothesis.shape
  local truth_shape = options.truth_shape or truth.shape
  if type(shape) ~= "table" or #shape ~= 2 or type(truth_shape) ~= "table" or
      #truth_shape ~= 2 then
    error(name .. " requires rank-2 input_shape and truth_shape", 3)
  end
  hypothesis = tf.cast(graph, hypothesis, hypothesis.dtype or "int32", "int32",
    name .. "/hypothesis")
  truth = tf.cast(graph, truth, truth.dtype or "int32", "int32",
    name .. "/truth")
  local hypothesis_indices, hypothesis_values, hypothesis_sparse_shape =
    sparse_sequence(graph, hypothesis, shape, name .. "/hypothesis")
  local truth_indices, truth_values, truth_sparse_shape = sparse_sequence(graph,
    truth, truth_shape, name .. "/truth")
  local desc = graph:new_operation("EditDistance", name .. "/distance")
  desc:add_input(hypothesis_indices)
  desc:add_input(hypothesis_values)
  desc:add_input(hypothesis_sparse_shape)
  desc:add_input(truth_indices)
  desc:add_input(truth_values)
  desc:add_input(truth_sparse_shape)
  desc:set_bool("normalize", false)
  return desc:finish(), shape, truth_shape
end

function Metrics.edit_distance(graph, hypothesis, truth, options)
  options = options or {}
  local name = options.name or "edit_distance"
  local values, _, _ = edit_distance_values(graph, hypothesis, truth, options,
    name)
  return values
end

Metrics.EditDistance = Metrics.edit_distance

function Metrics.word_error_rate(graph, hypothesis, truth, options)
  options = options or {}
  local name = options.name or "word_error_rate"
  local values, _, truth_shape = edit_distance_values(graph, hypothesis, truth,
    options, name)
  return tf.div(graph, values, tf.constant(graph, truth_shape[2],
    name .. "/length", "float32"), name, "float32")
end

Metrics.WordErrorRate = Metrics.word_error_rate

function Metrics.character_error_rate(graph, hypothesis, truth, options)
  options = options or {}
  local name = options.name or "character_error_rate"
  local values, shape, truth_shape = edit_distance_values(graph, hypothesis,
    truth, options, name)
  local length = math.max(shape[2], truth_shape[2])
  return tf.div(graph, values, tf.constant(graph, length,
    name .. "/length", "float32"), name, "float32")
end

Metrics.CharacterErrorRate = Metrics.character_error_rate

function Metrics.normalized_edit_distance(graph, hypothesis, truth, options)
  options = options or {}
  local name = options.name or "normalized_edit_distance"
  local values, shape, truth_shape = edit_distance_values(graph, hypothesis,
    truth, options, name)
  local length = math.max(shape[2], truth_shape[2])
  return tf.div(graph, values, tf.constant(graph, length,
    name .. "/length", "float32"), name, "float32")
end

Metrics.NormalizedEditDistance = Metrics.normalized_edit_distance

function Metrics.sequence_error_rate(graph, hypothesis, truth, options)
  return Metrics.word_error_rate(graph, hypothesis, truth, options)
end

Metrics.SequenceErrorRate = Metrics.sequence_error_rate

function Metrics.accuracy_at_edit_distance(graph, hypothesis, truth, threshold,
    options)
  options = options or {}
  local name = options.name or "accuracy_at_edit_distance"
  if type(threshold) ~= "number" or threshold < 0 then
    error(name .. " threshold must be non-negative", 3)
  end
  local values = Metrics.edit_distance(graph, hypothesis, truth, options)
  local correct = tf.cast(graph, tf.less_equal(graph, values,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.AccuracyAtEditDistance = Metrics.accuracy_at_edit_distance

local function box_components(graph, labels, predictions, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  local true_boxes = Ops.split(graph, labels, 4, -1, name .. "/true_boxes",
    "float32")
  local pred_boxes = Ops.split(graph, predictions, 4, -1,
    name .. "/pred_boxes", "float32")
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local function ordered(boxes, prefix)
    local x1 = Ops.minimum(graph, boxes[1], boxes[3], prefix .. "/x1",
      "float32")
    local y1 = Ops.minimum(graph, boxes[2], boxes[4], prefix .. "/y1",
      "float32")
    local x2 = Ops.maximum(graph, boxes[1], boxes[3], prefix .. "/x2",
      "float32")
    local y2 = Ops.maximum(graph, boxes[2], boxes[4], prefix .. "/y2",
      "float32")
    return x1, y1, x2, y2
  end
  local tx1, ty1, tx2, ty2 = ordered(true_boxes, name .. "/true")
  local px1, py1, px2, py2 = ordered(pred_boxes, name .. "/pred")
  local true_width = tf.sub(graph, tx2, tx1, name .. "/true_width", "float32")
  local true_height = tf.sub(graph, ty2, ty1, name .. "/true_height", "float32")
  local pred_width = tf.sub(graph, px2, px1, name .. "/pred_width", "float32")
  local pred_height = tf.sub(graph, py2, py1, name .. "/pred_height", "float32")
  local true_area = tf.mul(graph, true_width, true_height,
    name .. "/true_area", "float32")
  local pred_area = tf.mul(graph, pred_width, pred_height,
    name .. "/pred_area", "float32")
  local intersection_width = Ops.maximum(graph, tf.sub(graph, Ops.minimum(graph,
    tx2, px2, name .. "/intersect_x2", "float32"), Ops.maximum(graph, tx1, px1,
    name .. "/intersect_x1", "float32"), name .. "/intersect_width_raw",
    "float32"), zero, name .. "/intersect_width", "float32")
  local intersection_height = Ops.maximum(graph, tf.sub(graph, Ops.minimum(graph,
    ty2, py2, name .. "/intersect_y2", "float32"), Ops.maximum(graph, ty1, py1,
    name .. "/intersect_y1", "float32"), name .. "/intersect_height_raw",
    "float32"), zero, name .. "/intersect_height", "float32")
  local intersection = tf.mul(graph, intersection_width, intersection_height,
    name .. "/intersection", "float32")
  local union = tf.sub(graph, tf.add(graph, true_area, pred_area,
    name .. "/area_sum", "float32"), intersection, name .. "/union", "float32")
  union = tf.maximum(graph, union, tf.constant(graph, 1e-7,
    name .. "/union_epsilon", "float32"), name .. "/safe_union", "float32")
  local iou = tf.div(graph, intersection, union, name .. "/iou", "float32")
  local true_center_x = tf.div(graph, tf.add(graph, tx1, tx2,
    name .. "/true_center_x_sum", "float32"), tf.constant(graph, 2,
    name .. "/two_x", "float32"), name .. "/true_center_x", "float32")
  local true_center_y = tf.div(graph, tf.add(graph, ty1, ty2,
    name .. "/true_center_y_sum", "float32"), tf.constant(graph, 2,
    name .. "/two_y", "float32"), name .. "/true_center_y", "float32")
  local pred_center_x = tf.div(graph, tf.add(graph, px1, px2,
    name .. "/pred_center_x_sum", "float32"), tf.constant(graph, 2,
    name .. "/two_pred_x", "float32"), name .. "/pred_center_x", "float32")
  local pred_center_y = tf.div(graph, tf.add(graph, py1, py2,
    name .. "/pred_center_y_sum", "float32"), tf.constant(graph, 2,
    name .. "/two_pred_y", "float32"), name .. "/pred_center_y", "float32")
  local center_distance = tf.add(graph, tf.square(graph, tf.sub(graph,
    true_center_x, pred_center_x, name .. "/center_x_difference", "float32"),
    name .. "/center_x_squared", "float32"), tf.square(graph, tf.sub(graph,
      true_center_y, pred_center_y, name .. "/center_y_difference", "float32"),
    name .. "/center_y_squared", "float32"), name .. "/center_distance",
    "float32")
  local enclose_width = tf.sub(graph, Ops.maximum(graph, tx2, px2,
    name .. "/enclose_x2", "float32"), Ops.minimum(graph, tx1, px1,
    name .. "/enclose_x1", "float32"), name .. "/enclose_width", "float32")
  local enclose_height = tf.sub(graph, Ops.maximum(graph, ty2, py2,
    name .. "/enclose_y2", "float32"), Ops.minimum(graph, ty1, py1,
    name .. "/enclose_y1", "float32"), name .. "/enclose_height", "float32")
  local diagonal = tf.add(graph, tf.square(graph, enclose_width,
    name .. "/width_squared", "float32"), tf.square(graph, enclose_height,
    name .. "/height_squared", "float32"), name .. "/diagonal", "float32")
  diagonal = tf.maximum(graph, diagonal, tf.constant(graph, 1e-7,
    name .. "/diagonal_epsilon", "float32"), name .. "/safe_diagonal",
    "float32")
  return { iou = iou, center_distance = center_distance, diagonal = diagonal,
    labels = labels, predictions = predictions }
end

function Metrics.box_iou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "box_iou"
  local parts = box_components(graph, labels, predictions, name)
  return tf.reduce_mean(graph, parts.iou, { 0 }, name, "float32", false)
end

Metrics.BoxIOU = Metrics.box_iou

function Metrics.box_accuracy_at_iou(graph, labels, predictions, threshold,
    options)
  options = options or {}
  local name = options.name or "box_accuracy_at_iou"
  local parts = box_components(graph, labels, predictions, name)
  local correct = tf.cast(graph, tf.greater_equal(graph, parts.iou,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.BoxAccuracyAtIOU = Metrics.box_accuracy_at_iou

function Metrics.box_center_distance(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "box_center_distance"
  local parts = box_components(graph, labels, predictions, name)
  return tf.reduce_mean(graph, tf.sqrt(graph, parts.center_distance,
    name .. "/distance", "float32"), { 0 }, name, "float32", false)
end

Metrics.BoxCenterDistance = Metrics.box_center_distance

function Metrics.box_corner_error(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "box_corner_error"
  local parts = box_components(graph, labels, predictions, name)
  local error_value = tf.abs(graph, tf.sub(graph, parts.labels,
    parts.predictions, name .. "/difference", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, error_value,
    name .. "/flat", "float32"), { 0 }, name, "float32", false)
end

Metrics.BoxCornerError = Metrics.box_corner_error

function Metrics.box_diou(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "box_diou"
  local parts = box_components(graph, labels, predictions, name)
  local penalty = tf.div(graph, parts.center_distance, parts.diagonal,
    name .. "/penalty", "float32")
  local values = tf.sub(graph, parts.iou, penalty, name .. "/diou", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.BoxDIoU = Metrics.box_diou

local function residual_values(graph, labels, predictions, options, name)
  local target, output = regression_metric_values(graph, labels, predictions,
    name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape", 3)
  end
  local count = 1
  for _, dimension in ipairs(shape) do count = count * dimension end
  local flat_target = Ops.flatten(graph, target, name .. "/target_flat",
    "float32")
  local flat_output = Ops.flatten(graph, output, name .. "/output_flat",
    "float32")
  local residual = tf.sub(graph, flat_target, flat_output,
    name .. "/residual", "float32")
  return flat_target, flat_output, residual, count
end

function Metrics.forecast_bias(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "forecast_bias"
  local _, _, residual = residual_values(graph, labels, predictions, options,
    name)
  return tf.reduce_mean(graph, residual, { 0 }, name, "float32", false)
end

Metrics.ForecastBias = Metrics.forecast_bias

function Metrics.theil_u(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "theil_u"
  local target, output, residual = residual_values(graph, labels, predictions,
    options, name)
  local numerator = tf.sqrt(graph, tf.reduce_mean(graph, tf.square(graph,
    residual, name .. "/residual_squared", "float32"), { 0 },
    name .. "/mse", "float32", false), name .. "/rmse", "float32")
  local target_norm = tf.sqrt(graph, tf.reduce_mean(graph, tf.square(graph,
    target, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_mean", "float32", false), name .. "/target_norm",
    "float32")
  local output_norm = tf.sqrt(graph, tf.reduce_mean(graph, tf.square(graph,
    output, name .. "/output_squared", "float32"), { 0 },
    name .. "/output_mean", "float32", false), name .. "/output_norm",
    "float32")
  local denominator = tf.add(graph, target_norm, output_norm,
    name .. "/denominator", "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.TheilU = Metrics.theil_u

function Metrics.durbin_watson(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "durbin_watson"
  local _, _, residual, count = residual_values(graph, labels, predictions,
    options, name)
  if count < 2 then error(name .. " requires at least two values", 3) end
  local first = tf.slice(graph, residual, { 0 }, { count - 1 },
    name .. "/first", "float32")
  local second = tf.slice(graph, residual, { 1 }, { count - 1 },
    name .. "/second", "float32")
  local differences = tf.square(graph, tf.sub(graph, second, first,
    name .. "/difference", "float32"), name .. "/difference_squared", "float32")
  local numerator = tf.reduce_sum(graph, differences, { 0 },
    name .. "/numerator", "float32", false)
  local denominator = tf.reduce_sum(graph, tf.square(graph, residual,
    name .. "/residual_squared", "float32"), { 0 }, name .. "/denominator",
    "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.DurbinWatson = Metrics.durbin_watson

function Metrics.lag_one_autocorrelation(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "lag_one_autocorrelation"
  local _, _, residual, count = residual_values(graph, labels, predictions,
    options, name)
  if count < 2 then error(name .. " requires at least two values", 3) end
  local first = tf.slice(graph, residual, { 0 }, { count - 1 },
    name .. "/first", "float32")
  local second = tf.slice(graph, residual, { 1 }, { count - 1 },
    name .. "/second", "float32")
  local numerator = tf.reduce_sum(graph, tf.mul(graph, first, second,
    name .. "/product", "float32"), { 0 }, name .. "/numerator", "float32",
    false)
  local denominator = tf.reduce_sum(graph, tf.square(graph, residual,
    name .. "/residual_squared", "float32"), { 0 }, name .. "/denominator",
    "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.LagOneAutocorrelation = Metrics.lag_one_autocorrelation

function Metrics.tracking_signal(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "tracking_signal"
  local _, _, residual = residual_values(graph, labels, predictions, options,
    name)
  local total = tf.reduce_sum(graph, residual, { 0 }, name .. "/total",
    "float32", false)
  local absolute_mean = tf.reduce_mean(graph, tf.abs(graph, residual,
    name .. "/absolute", "float32"), { 0 }, name .. "/absolute_mean", "float32",
    false)
  absolute_mean = tf.maximum(graph, absolute_mean, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_mean", "float32")
  return tf.div(graph, total, absolute_mean, name, "float32")
end

Metrics.TrackingSignal = Metrics.tracking_signal

local function categorical_metric_counts(graph, labels, predictions, options,
    name)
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
  local true_negative = tf.reduce_sum(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_tn", "float32"), labels,
    name .. "/label_negative_tn", "float32"), tf.sub(graph, tf.constant(graph,
      1, name .. "/one_tn_prediction", "float32"), predictions,
      name .. "/prediction_negative_tn", "float32"),
    name .. "/true_negative_product", "float32"), { 0 },
    name .. "/true_negative", "float32", false)
  return true_positive, false_positive, false_negative, true_negative
end

local function categorical_metric_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Metrics.categorical_dice(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_dice"
  local true_positive, false_positive, false_negative = categorical_metric_counts(
    graph, labels, predictions, options, name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), true_positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/denominator",
    "float32")
  local dice = categorical_metric_ratio(graph, numerator, denominator,
    name .. "/per_class")
  return tf.reduce_mean(graph, dice, { 0 }, name, "float32", false)
end

Metrics.CategoricalDice = Metrics.categorical_dice

function Metrics.categorical_jaccard(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_jaccard"
  local true_positive, false_positive, false_negative = categorical_metric_counts(
    graph, labels, predictions, options, name)
  local union = tf.add(graph, true_positive, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/union", "float32")
  local iou = categorical_metric_ratio(graph, true_positive, union,
    name .. "/per_class")
  return tf.reduce_mean(graph, iou, { 0 }, name, "float32", false)
end

Metrics.CategoricalJaccard = Metrics.categorical_jaccard

function Metrics.categorical_tversky(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_tversky"
  local alpha = options.alpha or 0.7
  local beta = options.beta or 0.3
  local true_positive, false_positive, false_negative = categorical_metric_counts(
    graph, labels, predictions, options, name)
  local numerator = tf.add(graph, true_positive, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, tf.mul(graph,
    tf.constant(graph, alpha, name .. "/alpha", "float32"), false_positive,
    name .. "/alpha_fp", "float32"), tf.mul(graph, tf.constant(graph, beta,
      name .. "/beta", "float32"), false_negative, name .. "/beta_fn", "float32"),
    name .. "/denominator_errors", "float32"), name .. "/denominator", "float32")
  local tversky = categorical_metric_ratio(graph, numerator, denominator,
    name .. "/per_class")
  return tf.reduce_mean(graph, tversky, { 0 }, name, "float32", false)
end

Metrics.CategoricalTversky = Metrics.categorical_tversky

function Metrics.categorical_sensitivity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_sensitivity"
  local true_positive, _, false_negative = categorical_metric_counts(graph,
    labels, predictions, options, name)
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual", "float32")
  local recall = categorical_metric_ratio(graph, true_positive, actual,
    name .. "/per_class")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.CategoricalSensitivity = Metrics.categorical_sensitivity

function Metrics.categorical_specificity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "categorical_specificity"
  local _, false_positive, _, true_negative = categorical_metric_counts(graph,
    labels, predictions, options, name)
  local negative = tf.add(graph, true_negative, false_positive,
    name .. "/negative", "float32")
  local specificity = categorical_metric_ratio(graph, true_negative, negative,
    name .. "/per_class")
  return tf.reduce_mean(graph, specificity, { 0 }, name, "float32", false)
end

Metrics.CategoricalSpecificity = Metrics.categorical_specificity

local function cluster_labels(graph, labels, options, name)
  local shape = options.input_shape or labels.shape
  if type(shape) ~= "table" or #shape ~= 1 then
    error(name .. " requires a rank-1 input_shape", 3)
  end
  local values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/values")
  return values, shape[1]
end

local function pairwise_counts(graph, true_labels, pred_labels, name)
  local true_column = tf.expand_dims(graph, true_labels, 1,
    name .. "/true_column", "int32")
  local true_row = tf.expand_dims(graph, true_labels, 0,
    name .. "/true_row", "int32")
  local pred_column = tf.expand_dims(graph, pred_labels, 1,
    name .. "/pred_column", "int32")
  local pred_row = tf.expand_dims(graph, pred_labels, 0,
    name .. "/pred_row", "int32")
  local same_true = tf.cast(graph, tf.equal(graph, true_column, true_row,
    name .. "/same_true", "int32"), "bool", "float32",
    name .. "/same_true_float")
  local same_pred = tf.cast(graph, tf.equal(graph, pred_column, pred_row,
    name .. "/same_pred", "int32"), "bool", "float32",
    name .. "/same_pred_float")
  local true_positive = tf.reduce_sum(graph, tf.mul(graph, same_true, same_pred,
    name .. "/true_positive_product", "float32"), { 0, 1 },
    name .. "/true_positive", "float32", false)
  local false_positive = tf.reduce_sum(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_fp", "float32"), same_true,
    name .. "/true_negative_mask", "float32"), same_pred,
    name .. "/false_positive_product", "float32"), { 0, 1 },
    name .. "/false_positive", "float32", false)
  local false_negative = tf.reduce_sum(graph, tf.mul(graph, same_true, tf.sub(
    graph, tf.constant(graph, 1, name .. "/one_fn", "float32"), same_pred,
    name .. "/pred_negative", "float32"), name .. "/false_negative_product",
    "float32"), { 0, 1 }, name .. "/false_negative", "float32", false)
  local true_negative = tf.reduce_sum(graph, tf.mul(graph, tf.sub(graph,
    tf.constant(graph, 1, name .. "/one_tn", "float32"), same_true,
    name .. "/true_negative_tn", "float32"), tf.sub(graph, tf.constant(graph,
      1, name .. "/one_tn_pred", "float32"), same_pred,
      name .. "/pred_negative_tn", "float32"),
    name .. "/true_negative_product", "float32"), { 0, 1 },
    name .. "/true_negative", "float32", false)
  return true_positive, false_positive, false_negative, true_negative
end

function Metrics.rand_index(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "rand_index"
  local true_values, size = cluster_labels(graph, true_labels, options,
    name .. "/true")
  local pred_values = cluster_labels(graph, pred_labels,
    { input_shape = { size } }, name .. "/pred")
  local true_positive, _, _, true_negative = pairwise_counts(graph,
    true_values, pred_values, name)
  local agreements = tf.sub(graph, tf.add(graph, true_positive, true_negative,
    name .. "/agreements_raw", "float32"), tf.constant(graph, size,
    name .. "/diagonal", "float32"), name .. "/agreements", "float32")
  local total = size * (size - 1)
  return tf.div(graph, agreements, tf.constant(graph, total,
    name .. "/total", "float32"), name, "float32")
end

Metrics.RandIndex = Metrics.rand_index

function Metrics.pairwise_f1(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "pairwise_f1"
  local true_values, size = cluster_labels(graph, true_labels, options,
    name .. "/true")
  local pred_values = cluster_labels(graph, pred_labels,
    { input_shape = { size } }, name .. "/pred")
  local true_positive, false_positive, false_negative = pairwise_counts(graph,
    true_values, pred_values, name)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), true_positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/denominator",
    "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.PairwiseF1 = Metrics.pairwise_f1

local function combinations(graph, value, name)
  return tf.div(graph, tf.mul(graph, value, tf.sub(graph, value,
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/minus_one",
    "float32"), name .. "/product", "float32"), tf.constant(graph, 2,
    name .. "/two", "float32"), name, "float32")
end

local function contingency(graph, true_labels, pred_labels, options, name)
  local true_values, size = cluster_labels(graph, true_labels, options,
    name .. "/true")
  local pred_values = cluster_labels(graph, pred_labels,
    { input_shape = { size } }, name .. "/pred")
  local true_classes = options.num_true_classes
  local pred_classes = options.num_pred_classes
  if type(true_classes) ~= "number" or type(pred_classes) ~= "number" then
    error(name .. " requires num_true_classes and num_pred_classes", 3)
  end
  local true_one_hot = tf.one_hot(graph, true_values, true_classes,
    { name = name .. "/true_one_hot", dtype = "float32" })
  local pred_one_hot = tf.one_hot(graph, pred_values, pred_classes,
    { name = name .. "/pred_one_hot", dtype = "float32" })
  local transposed = tf.transpose(graph, true_one_hot, { 1, 0 },
    name .. "/true_transposed", "float32")
  local counts = tf.matmul(graph, transposed, pred_one_hot,
    name .. "/counts", "float32")
  return counts, size
end

function Metrics.adjusted_rand_index(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "adjusted_rand_index"
  local counts, size = contingency(graph, true_labels, pred_labels, options,
    name)
  local pair_counts = combinations(graph, counts, name .. "/pairs")
  local index = tf.reduce_sum(graph, pair_counts, { 0, 1 }, name .. "/index",
    "float32", false)
  local row_sums = tf.reduce_sum(graph, counts, { 1 }, name .. "/row_sums",
    "float32", false)
  local column_sums = tf.reduce_sum(graph, counts, { 0 },
    name .. "/column_sums", "float32", false)
  local row_pairs = tf.reduce_sum(graph, combinations(graph, row_sums,
    name .. "/row_pairs"), { 0 }, name .. "/row_total", "float32", false)
  local column_pairs = tf.reduce_sum(graph, combinations(graph, column_sums,
    name .. "/column_pairs"), { 0 }, name .. "/column_total", "float32", false)
  local total_pairs = combinations(graph, tf.constant(graph, size,
    name .. "/size", "float32"), name .. "/total_pairs")
  local expected = tf.div(graph, tf.mul(graph, row_pairs, column_pairs,
    name .. "/expected_product", "float32"), total_pairs,
    name .. "/expected", "float32")
  local maximum = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.add(graph, row_pairs, column_pairs, name .. "/pair_sum",
    "float32"), name .. "/maximum", "float32")
  local denominator = tf.sub(graph, maximum, expected,
    name .. "/denominator", "float32")
  local numerator = tf.sub(graph, index, expected, name .. "/numerator",
    "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.AdjustedRandIndex = Metrics.adjusted_rand_index

local function entropy(graph, counts, total, axis, name)
  local probabilities = tf.div(graph, counts, total,
    name .. "/probabilities", "float32")
  probabilities = tf.maximum(graph, probabilities, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_probabilities", "float32")
  local terms = tf.mul(graph, probabilities, tf.log(graph, probabilities,
    name .. "/log", "float32"), name .. "/terms", "float32")
  return tf.mul(graph, tf.reduce_sum(graph, terms, axis, name .. "/sum",
    "float32", false), tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name, "float32")
end

function Metrics.homogeneity(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "homogeneity"
  local counts, size = contingency(graph, true_labels, pred_labels, options,
    name)
  local total = tf.constant(graph, size, name .. "/total", "float32")
  local column_sums = tf.reduce_sum(graph, counts, { 0 },
    name .. "/column_sums", "float32", false)
  local conditional_terms = tf.mul(graph, tf.div(graph, counts, total,
    name .. "/joint", "float32"), tf.log(graph, tf.div(graph, tf.maximum(graph, counts,
    tf.constant(graph, 1e-12, name .. "/count_epsilon", "float32"),
    name .. "/safe_counts", "float32"),
    tf.maximum(graph, column_sums, tf.constant(graph, 1e-12,
      name .. "/epsilon", "float32"), name .. "/safe_columns", "float32"),
    name .. "/conditional", "float32"), name .. "/log_conditional", "float32"),
    name .. "/conditional_terms", "float32")
  local conditional = tf.mul(graph, tf.reduce_sum(graph, conditional_terms,
    { 0, 1 }, name .. "/conditional_sum", "float32", false),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/conditional_entropy", "float32")
  local true_sums = tf.reduce_sum(graph, counts, { 1 }, name .. "/true_sums",
    "float32", false)
  local true_entropy = entropy(graph, true_sums, total, { 0 },
    name .. "/true_entropy")
  true_entropy = tf.maximum(graph, true_entropy, tf.constant(graph, 1e-12,
    name .. "/entropy_epsilon", "float32"), name .. "/safe_entropy", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, conditional, true_entropy, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.Homogeneity = Metrics.homogeneity

function Metrics.completeness(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "completeness"
  local counts, size = contingency(graph, true_labels, pred_labels, options,
    name)
  local total = tf.constant(graph, size, name .. "/total", "float32")
  local row_sums = tf.reduce_sum(graph, counts, { 1 }, name .. "/row_sums",
    "float32", false)
  local conditional_terms = tf.mul(graph, tf.div(graph, counts, total,
    name .. "/joint", "float32"), tf.log(graph, tf.div(graph, tf.maximum(graph, counts,
    tf.constant(graph, 1e-12, name .. "/count_epsilon", "float32"),
    name .. "/safe_counts", "float32"),
    tf.maximum(graph, row_sums, tf.constant(graph, 1e-12,
      name .. "/epsilon", "float32"), name .. "/safe_rows", "float32"),
    name .. "/conditional", "float32"), name .. "/log_conditional", "float32"),
    name .. "/conditional_terms", "float32")
  local conditional = tf.mul(graph, tf.reduce_sum(graph, conditional_terms,
    { 0, 1 }, name .. "/conditional_sum", "float32", false),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/conditional_entropy", "float32")
  local pred_sums = tf.reduce_sum(graph, counts, { 0 }, name .. "/pred_sums",
    "float32", false)
  local pred_entropy = entropy(graph, pred_sums, total, { 0 },
    name .. "/pred_entropy")
  pred_entropy = tf.maximum(graph, pred_entropy, tf.constant(graph, 1e-12,
    name .. "/entropy_epsilon", "float32"), name .. "/safe_entropy", "float32")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, conditional, pred_entropy, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.Completeness = Metrics.completeness

function Metrics.v_measure(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "v_measure"
  local homogeneity = Metrics.homogeneity(graph, true_labels, pred_labels,
    { input_shape = options.input_shape, num_true_classes =
      options.num_true_classes, num_pred_classes = options.num_pred_classes,
      name = name .. "/homogeneity" })
  local completeness = Metrics.completeness(graph, true_labels, pred_labels,
    { input_shape = options.input_shape, num_true_classes =
      options.num_true_classes, num_pred_classes = options.num_pred_classes,
      name = name .. "/completeness" })
  local total = tf.add(graph, homogeneity, completeness, name .. "/total",
    "float32")
  total = tf.maximum(graph, total, tf.constant(graph, 1e-12, name .. "/epsilon",
    "float32"), name .. "/safe_total", "float32")
  return tf.div(graph, tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), tf.mul(graph, homogeneity, completeness,
    name .. "/product", "float32"), name .. "/numerator", "float32"), total,
    name, "float32")
end

Metrics.VMeasure = Metrics.v_measure

function Metrics.fowlkes_mallows_score(graph, true_labels, pred_labels, options)
  options = options or {}
  local name = options.name or "fowlkes_mallows_score"
  local true_values, size = cluster_labels(graph, true_labels, options,
    name .. "/true")
  local pred_values = cluster_labels(graph, pred_labels,
    { input_shape = { size } }, name .. "/pred")
  local true_positive, false_positive, false_negative = pairwise_counts(graph,
    true_values, pred_values, name)
  local positive = tf.add(graph, true_positive, false_positive,
    name .. "/positive", "float32")
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual", "float32")
  local denominator = tf.sqrt(graph, tf.mul(graph, positive, actual,
    name .. "/denominator_product", "float32"), name .. "/denominator",
    "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, true_positive, denominator, name, "float32")
end

Metrics.FowlkesMallowsScore = Metrics.fowlkes_mallows_score

local function clustering_features(graph, features, labels, options, name)
  local shape = options.input_shape or features.shape
  local classes = options.num_pred_classes
  if type(shape) ~= "table" or #shape ~= 2 or type(classes) ~= "number" then
    error(name .. " requires rank-2 features and num_pred_classes", 3)
  end
  local values = tf.cast(graph, features, features.dtype or "float32",
    "float32", name .. "/features")
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local one_hot = tf.one_hot(graph, targets, classes,
    { name = name .. "/one_hot", dtype = "float32" })
  local counts = tf.reduce_sum(graph, one_hot, { 0 }, name .. "/counts",
    "float32", false)
  local sums = tf.matmul(graph, tf.transpose(graph, one_hot, { 1, 0 },
    name .. "/one_hot_transposed", "float32"), values, name .. "/sums",
    "float32")
  local safe_counts = tf.maximum(graph, counts, tf.constant(graph, 1e-12,
    name .. "/count_epsilon", "float32"), name .. "/safe_counts", "float32")
  local centroids = tf.div(graph, sums, tf.expand_dims(graph, safe_counts, 1,
    name .. "/counts_expanded", "float32"), name .. "/centroids", "float32")
  return values, targets, one_hot, counts, safe_counts, centroids, shape
end

local function metric_identity_matrix(graph, size, name, dtype)
  local values = {}
  for row = 1, size do
    values[row] = {}
    for column = 1, size do values[row][column] = row == column and 1 or 0 end
  end
  return tf.constant(graph, values, name, dtype)
end

function Metrics.calinski_harabasz_index(graph, features, labels, options)
  options = options or {}
  local name = options.name or "calinski_harabasz_index"
  local values, _, one_hot, counts, _, centroids, shape = clustering_features(
    graph, features, labels, options, name)
  local overall = tf.reduce_mean(graph, values, { 0 }, name .. "/overall",
    "float32", false)
  local centroid_difference = tf.sub(graph, centroids, overall,
    name .. "/centroid_difference", "float32")
  local between = tf.reduce_sum(graph, tf.mul(graph, counts, tf.reduce_sum(
    graph, tf.square(graph, centroid_difference, name .. "/centroid_squared",
      "float32"), { 1 }, name .. "/centroid_distance", "float32", false),
    name .. "/between_product", "float32"), { 0 }, name .. "/between",
    "float32", false)
  local assigned = tf.matmul(graph, one_hot, centroids,
    name .. "/assigned", "float32")
  local within = tf.reduce_sum(graph, tf.reduce_sum(graph, tf.square(graph,
    tf.sub(graph, values, assigned, name .. "/within_difference", "float32"),
    name .. "/within_squared", "float32"), { 1 }, name .. "/within_distance",
    "float32", false), { 0 }, name .. "/within", "float32", false)
  local classes = options.num_pred_classes
  local between_scale = tf.constant(graph, classes - 1, name .. "/between_df",
    "float32")
  local within_scale = tf.constant(graph, shape[1] - classes,
    name .. "/within_df", "float32")
  within = tf.maximum(graph, within, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_within", "float32")
  return tf.mul(graph, tf.div(graph, between, between_scale,
    name .. "/between_mean", "float32"), tf.div(graph, within_scale, within,
    name .. "/inverse_within", "float32"), name, "float32")
end

Metrics.CalinskiHarabaszIndex = Metrics.calinski_harabasz_index

function Metrics.davies_bouldin_index(graph, features, labels, options)
  options = options or {}
  local name = options.name or "davies_bouldin_index"
  local values, _, one_hot, _, safe_counts, centroids = clustering_features(
    graph, features, labels, options, name)
  local difference = tf.sub(graph, tf.expand_dims(graph, values, 1,
    name .. "/values_expanded", "float32"), tf.expand_dims(graph, centroids, 0,
    name .. "/centroids_expanded", "float32"), name .. "/difference", "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 2 }, name .. "/squared_sum",
    "float32", false), name .. "/distances", "float32")
  local scatter = tf.div(graph, tf.reduce_sum(graph, tf.mul(graph, one_hot,
    distances, name .. "/scatter_product", "float32"), { 0 },
    name .. "/scatter_sum", "float32", false), safe_counts,
    name .. "/scatter", "float32")
  local centroid_difference = tf.sub(graph, tf.expand_dims(graph, centroids, 1,
    name .. "/centroids_column", "float32"), tf.expand_dims(graph, centroids, 0,
    name .. "/centroids_row", "float32"), name .. "/centroid_difference",
    "float32")
  local centroid_distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(
    graph, centroid_difference, name .. "/centroid_squared", "float32"), { 2 },
    name .. "/centroid_squared_sum", "float32", false),
    name .. "/centroid_distances", "float32")
  centroid_distances = tf.maximum(graph, centroid_distances, tf.constant(graph,
    1e-12, name .. "/distance_epsilon", "float32"),
    name .. "/safe_centroid_distances", "float32")
  local ratios = tf.div(graph, tf.add(graph, tf.expand_dims(graph, scatter, 1,
    name .. "/scatter_column", "float32"), tf.expand_dims(graph, scatter, 0,
    name .. "/scatter_row", "float32"), name .. "/scatter_pair_sum",
    "float32"), centroid_distances, name .. "/ratios", "float32")
  local classes = options.num_pred_classes
  local identity = metric_identity_matrix(graph, classes,
    name .. "/identity", "float32")
  ratios = tf.mul(graph, ratios, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), identity, name .. "/off_diagonal",
    "float32"), name .. "/masked_ratios", "float32")
  local maximum = tf.reduce_max(graph, ratios, { 1 }, name .. "/maximum",
    "float32", false)
  return tf.reduce_mean(graph, maximum, { 0 }, name, "float32", false)
end

Metrics.DaviesBouldinIndex = Metrics.davies_bouldin_index

function Metrics.silhouette_score(graph, features, labels, options)
  options = options or {}
  local name = options.name or "silhouette_score"
  local values, targets, one_hot, counts, safe_counts = clustering_features(
    graph, features, labels, options, name)
  local column = tf.expand_dims(graph, values, 1, name .. "/column", "float32")
  local row = tf.expand_dims(graph, values, 0, name .. "/row", "float32")
  local difference = tf.sub(graph, column, row, name .. "/difference",
    "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 2 }, name .. "/squared_sum",
    "float32", false), name .. "/distances", "float32")
  local same = tf.cast(graph, tf.equal(graph, tf.expand_dims(graph, targets, 1,
    name .. "/targets_column", "int32"), tf.expand_dims(graph, targets, 0,
    name .. "/targets_row", "int32"), name .. "/same", "int32"), "bool",
    "float32", name .. "/same_float")
  local own_counts = tf.gather(graph, counts, targets, 0,
    name .. "/own_counts", "float32", "int32")
  own_counts = tf.maximum(graph, tf.sub(graph, own_counts, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/minus_one", "float32"),
    tf.constant(graph, 1e-12, name .. "/own_epsilon", "float32"),
    name .. "/safe_own_counts", "float32")
  local within = tf.div(graph, tf.reduce_sum(graph, tf.mul(graph, distances,
    same, name .. "/within_product", "float32"), { 1 }, name .. "/within_sum",
    "float32", false), own_counts, name .. "/within", "float32")
  local cluster_means = tf.div(graph, tf.matmul(graph, distances, one_hot,
    name .. "/cluster_sums", "float32"), tf.expand_dims(graph, safe_counts, 0,
    name .. "/counts_row", "float32"), name .. "/cluster_means", "float32")
  local own_mask = tf.mul(graph, one_hot, tf.constant(graph, 1e9,
    name .. "/large", "float32"), name .. "/own_mask", "float32")
  cluster_means = tf.add(graph, cluster_means, own_mask,
    name .. "/masked_means", "float32")
  local nearest = tf.reduce_min(graph, cluster_means, { 1 },
    name .. "/nearest", "float32", false)
  local denominator = tf.maximum(graph, tf.maximum(graph, within, nearest,
    name .. "/pair_max", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local values_out = tf.div(graph, tf.sub(graph, nearest, within,
    name .. "/sample_difference", "float32"), denominator, name .. "/samples",
    "float32")
  return tf.reduce_mean(graph, values_out, { 0 }, name, "float32", false)
end

Metrics.SilhouetteScore = Metrics.silhouette_score

local function multiclass_average_counts(graph, labels, predictions, options, name)
  local classes = options.num_classes
  if type(classes) ~= "number" or classes % 1 ~= 0 or classes < 1 then
    error(name .. " requires a positive num_classes", 3)
  end
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/targets")
  local outputs = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, predictions,
    predictions.dtype or "int32", "int32", name .. "/predictions_int"),
    name .. "/predictions", "int32"), "int32", "int32",
    name .. "/outputs")
  local true_positive, false_positive, false_negative = {}, {}, {}
  for index = 1, classes do
    local target_mask = tf.cast(graph, tf.equal(graph, targets,
      tf.constant(graph, index - 1, name .. "/class_" .. index, "int32"),
      name .. "/target_mask_" .. index, "int32"), "bool", "float32",
      name .. "/target_float_" .. index)
    local output_mask = tf.cast(graph, tf.equal(graph, outputs,
      tf.constant(graph, index - 1, name .. "/output_class_" .. index,
        "int32"), name .. "/output_mask_" .. index, "int32"), "bool",
      "float32", name .. "/output_float_" .. index)
    true_positive[index] = tf.reduce_sum(graph, tf.mul(graph, target_mask,
      output_mask, name .. "/true_positive_product_" .. index, "float32"),
      { 0 }, name .. "/true_positive_" .. index, "float32", false)
    false_positive[index] = tf.reduce_sum(graph, tf.mul(graph, tf.sub(graph,
      tf.constant(graph, 1, name .. "/one_fp_" .. index, "float32"),
      target_mask, name .. "/target_negative_" .. index, "float32"),
      output_mask, name .. "/false_positive_product_" .. index, "float32"),
      { 0 }, name .. "/false_positive_" .. index, "float32", false)
    false_negative[index] = tf.reduce_sum(graph, tf.mul(graph, target_mask,
      tf.sub(graph, tf.constant(graph, 1, name .. "/one_fn_" .. index,
        "float32"), output_mask, name .. "/output_negative_" .. index,
      "float32"), name .. "/false_negative_product_" .. index, "float32"),
      { 0 }, name .. "/false_negative_" .. index, "float32", false)
  end
  return tf.stack(graph, true_positive, 0, name .. "/true_positive", "float32"),
    tf.stack(graph, false_positive, 0, name .. "/false_positive", "float32"),
    tf.stack(graph, false_negative, 0, name .. "/false_negative", "float32")
end

local function multiclass_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Metrics.macro_precision(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "macro_precision"
  local true_positive, false_positive = multiclass_average_counts(graph, labels,
    predictions, options, name)
  local precision = multiclass_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_positive, name .. "/predicted", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, precision, { 0 }, name, "float32", false)
end

Metrics.MacroPrecision = Metrics.macro_precision

function Metrics.macro_recall(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "macro_recall"
  local true_positive, _, false_negative = multiclass_average_counts(graph, labels,
    predictions, options, name)
  local recall = multiclass_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_negative, name .. "/actual", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.MacroRecall = Metrics.macro_recall

function Metrics.weighted_precision(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "weighted_precision"
  local true_positive, false_positive, false_negative = multiclass_average_counts(graph,
    labels, predictions, options, name)
  local precision = multiclass_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_positive, name .. "/predicted", "float32"),
    name .. "/per_class")
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual", "float32")
  local weighted = tf.reduce_sum(graph, tf.mul(graph, actual, precision,
    name .. "/weighted", "float32"), { 0 }, name .. "/weighted_sum", "float32",
    false)
  local total = tf.reduce_sum(graph, actual, { 0 }, name .. "/total",
    "float32", false)
  return multiclass_ratio(graph, weighted, total, name)
end

Metrics.WeightedPrecision = Metrics.weighted_precision

function Metrics.weighted_recall(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "weighted_recall"
  local true_positive, _, false_negative = multiclass_average_counts(graph, labels,
    predictions, options, name)
  local recall = multiclass_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_negative, name .. "/actual", "float32"),
    name .. "/per_class")
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual_total", "float32")
  local weighted = tf.reduce_sum(graph, tf.mul(graph, actual, recall,
    name .. "/weighted", "float32"), { 0 }, name .. "/weighted_sum", "float32",
    false)
  local total = tf.reduce_sum(graph, actual, { 0 }, name .. "/total",
    "float32", false)
  return multiclass_ratio(graph, weighted, total, name)
end

Metrics.WeightedRecall = Metrics.weighted_recall

function Metrics.micro_f1(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "micro_f1"
  local true_positive, false_positive, false_negative = multiclass_average_counts(graph,
    labels, predictions, options, name)
  local positive = tf.reduce_sum(graph, true_positive, { 0 },
    name .. "/true_positive_sum", "float32", false)
  local false_positive_total = tf.reduce_sum(graph, false_positive, { 0 },
    name .. "/false_positive_sum", "float32", false)
  local false_negative_total = tf.reduce_sum(graph, false_negative, { 0 },
    name .. "/false_negative_sum", "float32", false)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph,
    false_positive_total, false_negative_total, name .. "/errors", "float32"),
    name .. "/denominator", "float32")
  return multiclass_ratio(graph, numerator, denominator, name)
end

Metrics.MicroF1 = Metrics.micro_f1

local function multilabel_average_counts(graph, labels, predictions, options,
    name)
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, false_positive, false_negative = multilabel_counts(graph,
    label_float, prediction_float, name)
  local actual = tf.add(graph, true_positive, false_negative,
    name .. "/actual_total", "float32")
  return true_positive, false_positive, false_negative, actual
end

function Metrics.multilabel_micro_precision(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_micro_precision"
  local true_positive, false_positive = multilabel_average_counts(graph, labels,
    predictions, options, name)
  local positive = tf.reduce_sum(graph, true_positive, { 0 },
    name .. "/true_positive_sum", "float32", false)
  local predicted = tf.reduce_sum(graph, tf.add(graph, true_positive,
    false_positive, name .. "/predicted_total", "float32"), { 0 },
    name .. "/predicted_sum", "float32", false)
  return safe_ratio(graph, positive, predicted, name)
end

Metrics.MultilabelMicroPrecision = Metrics.multilabel_micro_precision

function Metrics.multilabel_micro_recall(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_micro_recall"
  local true_positive, _, false_negative = multilabel_average_counts(graph,
    labels, predictions, options, name)
  local positive = tf.reduce_sum(graph, true_positive, { 0 },
    name .. "/true_positive_sum", "float32", false)
  local actual = tf.reduce_sum(graph, tf.add(graph, true_positive,
    false_negative, name .. "/actual_values", "float32"), { 0 },
    name .. "/actual_sum", "float32", false)
  return safe_ratio(graph, positive, actual, name)
end

Metrics.MultilabelMicroRecall = Metrics.multilabel_micro_recall

function Metrics.multilabel_micro_f1(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_micro_f1"
  local true_positive, false_positive, false_negative =
    multilabel_average_counts(graph, labels, predictions, options, name)
  local positive = tf.reduce_sum(graph, true_positive, { 0 },
    name .. "/true_positive_sum", "float32", false)
  local false_positive_total = tf.reduce_sum(graph, false_positive, { 0 },
    name .. "/false_positive_sum", "float32", false)
  local false_negative_total = tf.reduce_sum(graph, false_negative, { 0 },
    name .. "/false_negative_sum", "float32", false)
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), positive, name .. "/numerator", "float32")
  local denominator = tf.add(graph, numerator, tf.add(graph,
    false_positive_total, false_negative_total, name .. "/errors", "float32"),
    name .. "/denominator", "float32")
  return safe_ratio(graph, numerator, denominator, name)
end

Metrics.MultilabelMicroF1 = Metrics.multilabel_micro_f1

function Metrics.multilabel_weighted_precision(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_weighted_precision"
  local true_positive, false_positive, _, actual = multilabel_average_counts(
    graph, labels, predictions, options, name)
  local precision = safe_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_positive, name .. "/predicted_total", "float32"),
    name .. "/per_class")
  local weighted = tf.reduce_sum(graph, tf.mul(graph, actual, precision,
    name .. "/weighted", "float32"), { 0 }, name .. "/weighted_sum", "float32",
    false)
  local total = tf.reduce_sum(graph, actual, { 0 }, name .. "/total",
    "float32", false)
  return safe_ratio(graph, weighted, total, name)
end

Metrics.MultilabelWeightedPrecision = Metrics.multilabel_weighted_precision

function Metrics.multilabel_weighted_recall(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_weighted_recall"
  local true_positive, _, false_negative, actual = multilabel_average_counts(
    graph, labels, predictions, options, name)
  local recall = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
    false_negative, name .. "/actual_values", "float32"), name .. "/per_class")
  local weighted = tf.reduce_sum(graph, tf.mul(graph, actual, recall,
    name .. "/weighted", "float32"), { 0 }, name .. "/weighted_sum", "float32",
    false)
  local total = tf.reduce_sum(graph, actual, { 0 }, name .. "/total",
    "float32", false)
  return safe_ratio(graph, weighted, total, name)
end

Metrics.MultilabelWeightedRecall = Metrics.multilabel_weighted_recall

local function multilabel_extra_counts(graph, labels, predictions, options, name)
  local _, _, label_float, prediction_float = multilabel_values(graph, labels,
    predictions, options, name)
  local true_positive, false_positive, false_negative = multilabel_counts(graph,
    label_float, prediction_float, name)
  local label_negative = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_tn", "float32"), label_float, name .. "/label_negative",
    "float32")
  local prediction_negative = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_prediction_tn", "float32"), prediction_float,
    name .. "/prediction_negative", "float32")
  local true_negative = tf.reduce_sum(graph, tf.mul(graph, label_negative,
    prediction_negative, name .. "/true_negative_product", "float32"), { 0 },
    name .. "/true_negative", "float32", false)
  return true_positive, false_positive, false_negative, true_negative,
    label_float
end

function Metrics.multilabel_specificity(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_specificity"
  local _, false_positive, _, true_negative = multilabel_extra_counts(graph,
    labels, predictions, options, name)
  local specificity = safe_ratio(graph, true_negative, tf.add(graph,
    true_negative, false_positive, name .. "/negative", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, specificity, { 0 }, name, "float32", false)
end

Metrics.MultilabelSpecificity = Metrics.multilabel_specificity

function Metrics.multilabel_balanced_accuracy(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_balanced_accuracy"
  local true_positive, _, false_negative = multilabel_extra_counts(graph,
    labels, predictions, options, name)
  local recall = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
    false_negative, name .. "/actual_total", "float32"), name .. "/per_class")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.MultilabelBalancedAccuracy = Metrics.multilabel_balanced_accuracy

function Metrics.multilabel_prevalence(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_prevalence"
  local _, _, _, _, label_float = multilabel_extra_counts(graph, labels,
    predictions, options, name)
  return tf.reduce_mean(graph, label_float, { 0, 1 }, name, "float32", false)
end

Metrics.MultilabelPrevalence = Metrics.multilabel_prevalence

function Metrics.multilabel_accuracy_per_class(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_accuracy_per_class"
  local true_positive, false_positive, false_negative, true_negative =
    multilabel_extra_counts(graph, labels, predictions, options, name)
  local correct = tf.add(graph, true_positive, true_negative,
    name .. "/correct", "float32")
  local total = tf.add(graph, correct, tf.add(graph, false_positive,
    false_negative, name .. "/errors", "float32"), name .. "/total", "float32")
  local accuracy = safe_ratio(graph, correct, total, name .. "/per_class")
  return tf.reduce_mean(graph, accuracy, { 0 }, name, "float32", false)
end

Metrics.MultilabelAccuracyPerClass = Metrics.multilabel_accuracy_per_class

function Metrics.multilabel_false_positive_rate(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_false_positive_rate"
  local _, false_positive, _, true_negative = multilabel_extra_counts(graph,
    labels, predictions, options, name)
  local rate = safe_ratio(graph, false_positive, tf.add(graph, false_positive,
    true_negative, name .. "/negative", "float32"), name .. "/per_class")
  return tf.reduce_mean(graph, rate, { 0 }, name, "float32", false)
end

Metrics.MultilabelFalsePositiveRate = Metrics.multilabel_false_positive_rate

function Metrics.multilabel_negative_predictive_value(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_negative_predictive_value"
  local _, _, false_negative, true_negative = multilabel_extra_counts(graph,
    labels, predictions, options, name)
  local values = safe_ratio(graph, true_negative, tf.add(graph, true_negative,
    false_negative, name .. "/negative_actual", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.MultilabelNegativePredictiveValue =
  Metrics.multilabel_negative_predictive_value

function Metrics.multilabel_false_discovery_rate(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_false_discovery_rate"
  local true_positive, false_positive = multilabel_extra_counts(graph, labels,
    predictions, options, name)
  local values = safe_ratio(graph, false_positive, tf.add(graph, true_positive,
    false_positive, name .. "/predicted_positive", "float32"),
    name .. "/per_class")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.MultilabelFalseDiscoveryRate = Metrics.multilabel_false_discovery_rate

function Metrics.multilabel_false_omission_rate(graph, labels, predictions,
    options)
  options = options or {}
  local name = options.name or "multilabel_false_omission_rate"
  local _, _, false_negative, true_negative = multilabel_extra_counts(graph,
    labels, predictions, options, name)
  local values = safe_ratio(graph, false_negative, tf.add(graph, false_negative,
    true_negative, name .. "/negative_actual", "float32"), name .. "/per_class")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.MultilabelFalseOmissionRate = Metrics.multilabel_false_omission_rate

function Metrics.multilabel_markedness(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_markedness"
  local true_positive, false_positive, false_negative, true_negative =
    multilabel_extra_counts(graph, labels, predictions, options, name)
  local precision = safe_ratio(graph, true_positive, tf.add(graph,
    true_positive, false_positive, name .. "/predicted_positive", "float32"),
    name .. "/precision")
  local omission = safe_ratio(graph, false_negative, tf.add(graph,
    false_negative, true_negative, name .. "/negative_actual", "float32"),
    name .. "/omission")
  local values = tf.sub(graph, precision, omission, name .. "/per_class",
    "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.MultilabelMarkedness = Metrics.multilabel_markedness

function Metrics.multilabel_informedness(graph, labels, predictions, options)
  options = options or {}
  local name = options.name or "multilabel_informedness"
  local true_positive, false_positive, false_negative, true_negative =
    multilabel_extra_counts(graph, labels, predictions, options, name)
  local recall = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
    false_negative, name .. "/actual_total", "float32"), name .. "/recall")
  local specificity = safe_ratio(graph, true_negative, tf.add(graph,
    true_negative, false_positive, name .. "/negative", "float32"),
    name .. "/specificity")
  local values = tf.sub(graph, tf.add(graph, recall, specificity,
    name .. "/sum", "float32"), tf.constant(graph, 1, name .. "/one",
    "float32"), name .. "/per_class", "float32")
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.MultilabelInformedness = Metrics.multilabel_informedness

local function interval_values(graph, labels, lower, upper, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  lower = tf.cast(graph, lower, lower.dtype or "float32", "float32",
    name .. "/lower")
  upper = tf.cast(graph, upper, upper.dtype or "float32", "float32",
    name .. "/upper")
  local above = tf.cast(graph, tf.greater_equal(graph, labels, lower,
    name .. "/above_lower", "float32"), "bool", "float32",
    name .. "/above_lower_float")
  local below = tf.cast(graph, tf.less_equal(graph, labels, upper,
    name .. "/below_upper", "float32"), "bool", "float32",
    name .. "/below_upper_float")
  local inside = tf.mul(graph, above, below, name .. "/inside", "float32")
  local low_penalty = tf.maximum(graph, tf.sub(graph, lower, labels,
    name .. "/low_difference", "float32"), tf.constant(graph, 0,
    name .. "/zero_low", "float32"), name .. "/low_penalty", "float32")
  local high_penalty = tf.maximum(graph, tf.sub(graph, labels, upper,
    name .. "/high_difference", "float32"), tf.constant(graph, 0,
    name .. "/zero_high", "float32"), name .. "/high_penalty", "float32")
  return labels, lower, upper, inside, low_penalty, high_penalty
end

function Metrics.prediction_interval_coverage(graph, labels, lower, upper,
    options)
  options = options or {}
  local name = options.name or "prediction_interval_coverage"
  local _, _, _, inside = interval_values(graph, labels, lower, upper, name)
  return tf.reduce_mean(graph, Ops.flatten(graph, inside, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.PredictionIntervalCoverage = Metrics.prediction_interval_coverage

function Metrics.average_interval_width(graph, labels, lower, upper, options)
  options = options or {}
  local name = options.name or "average_interval_width"
  local _, lower_values, upper_values = interval_values(graph, labels, lower,
    upper, name)
  local width = tf.sub(graph, upper_values, lower_values, name .. "/width",
    "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, width, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.AverageIntervalWidth = Metrics.average_interval_width

function Metrics.interval_penalty(graph, labels, lower, upper, options)
  options = options or {}
  local name = options.name or "interval_penalty"
  local _, _, _, _, low_penalty, high_penalty = interval_values(graph, labels,
    lower, upper, name)
  local values = tf.add(graph, low_penalty, high_penalty,
    name .. "/mean_values", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.IntervalPenalty = Metrics.interval_penalty

function Metrics.interval_score(graph, labels, lower, upper, options)
  options = options or {}
  local name = options.name or "interval_score"
  local alpha = options.alpha or 0.05
  if type(alpha) ~= "number" or alpha <= 0 or alpha >= 1 then
    error(name .. " alpha must be in (0, 1)", 3)
  end
  local _, lower_values, upper_values, _, low_penalty, high_penalty =
    interval_values(graph, labels, lower, upper, name)
  local width = tf.sub(graph, upper_values, lower_values, name .. "/width",
    "float32")
  local penalty = tf.mul(graph, tf.add(graph, low_penalty, high_penalty,
    name .. "/penalty", "float32"), tf.constant(graph, 2 / alpha,
    name .. "/scale", "float32"), name .. "/scaled_penalty", "float32")
  local values = tf.add(graph, width, penalty, name .. "/scores", "float32")
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.IntervalScore = Metrics.interval_score

function Metrics.coverage_error(graph, labels, lower, upper, options)
  options = options or {}
  local name = options.name or "coverage_error"
  local alpha = options.alpha or 0.05
  local _, _, _, inside = interval_values(graph, labels, lower, upper, name)
  local coverage = tf.reduce_mean(graph, Ops.flatten(graph, inside,
    name .. "/flat", "float32"), { 0 }, name .. "/coverage", "float32", false)
  return tf.abs(graph, tf.sub(graph, coverage, tf.constant(graph, 1 - alpha,
    name .. "/target", "float32"), name .. "/difference", "float32"), name,
    "float32")
end

Metrics.CoverageError = Metrics.coverage_error

local function pinball_values(graph, labels, predictions, quantile, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  if type(quantile) ~= "number" or quantile < 0 or quantile > 1 then
    error(name .. " quantile must be in [0, 1]", 3)
  end
  local difference = tf.sub(graph, labels, predictions,
    name .. "/difference", "float32")
  local positive = tf.mul(graph, tf.constant(graph, quantile,
    name .. "/quantile", "float32"), difference, name .. "/positive", "float32")
  local negative = tf.mul(graph, tf.constant(graph, quantile - 1,
    name .. "/quantile_minus_one", "float32"), difference, name .. "/negative",
    "float32")
  return tf.maximum(graph, tf.maximum(graph, positive, negative,
    name .. "/maximum", "float32"), tf.constant(graph, 0, name .. "/zero",
    "float32"), name .. "/values", "float32")
end

function Metrics.quantile_loss(graph, labels, predictions, quantile, options)
  options = options or {}
  local name = options.name or "quantile_loss"
  local values = pinball_values(graph, labels, predictions, quantile, name)
  return tf.reduce_mean(graph, Ops.flatten(graph, values, name .. "/flat",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.QuantileLoss = Metrics.quantile_loss

function Metrics.mean_pinball_loss(graph, labels, predictions, quantiles,
    options)
  options = options or {}
  local name = options.name or "mean_pinball_loss"
  if type(predictions) ~= "table" or type(quantiles) ~= "table" or
      #predictions ~= #quantiles then
    error(name .. " requires matching prediction and quantile lists", 3)
  end
  local total
  for index, prediction in ipairs(predictions) do
    local values = pinball_values(graph, labels, prediction, quantiles[index],
      name .. "/quantile_" .. index)
    local mean = tf.reduce_mean(graph, Ops.flatten(graph, values,
      name .. "/flat_" .. index, "float32"), { 0 }, name .. "/mean_" .. index,
      "float32", false)
    total = total == nil and mean or tf.add(graph, total, mean,
      name .. "/total_" .. index, "float32")
  end
  return tf.div(graph, total, tf.constant(graph, #predictions,
    name .. "/count", "float32"), name, "float32")
end

Metrics.MeanPinballLoss = Metrics.mean_pinball_loss

function Metrics.crps(graph, labels, predictions, quantiles, options)
  options = options or {}
  local name = options.name or "crps"
  local mean = Metrics.mean_pinball_loss(graph, labels, predictions, quantiles,
    { name = name .. "/pinball" })
  return tf.mul(graph, mean, tf.constant(graph, 2, name .. "/two", "float32"),
    name, "float32")
end

Metrics.CRPS = Metrics.crps

function Metrics.weighted_interval_score(graph, labels, lower, upper, options)
  options = options or {}
  local name = options.name or "weighted_interval_score"
  return Metrics.interval_score(graph, labels, lower, upper,
    { alpha = options.alpha, name = name })
end

Metrics.WeightedIntervalScore = Metrics.weighted_interval_score

function Metrics.quantile_calibration_error(graph, labels, predictions,
    quantiles, options)
  options = options or {}
  local name = options.name or "quantile_calibration_error"
  if type(predictions) ~= "table" or type(quantiles) ~= "table" or
      #predictions ~= #quantiles then
    error(name .. " requires matching prediction and quantile lists", 3)
  end
  local total
  for index, prediction in ipairs(predictions) do
    local label_values = tf.cast(graph, labels, labels.dtype or "float32",
      "float32", name .. "/labels_" .. index)
    local prediction_values = tf.cast(graph, prediction,
      prediction.dtype or "float32", "float32",
      name .. "/predictions_" .. index)
    local below = tf.cast(graph, tf.less_equal(graph, label_values,
      prediction_values, name .. "/below_" .. index, "float32"), "bool",
      "float32", name .. "/below_float_" .. index)
    local coverage = tf.reduce_mean(graph, below, { 0 },
      name .. "/coverage_" .. index, "float32", false)
    local error_value = tf.abs(graph, tf.sub(graph, coverage,
      tf.constant(graph, quantiles[index], name .. "/quantile_" .. index,
        "float32"), name .. "/difference_" .. index, "float32"),
      name .. "/error_" .. index, "float32")
    total = total == nil and error_value or tf.add(graph, total, error_value,
      name .. "/total_" .. index, "float32")
  end
  return tf.div(graph, total, tf.constant(graph, #predictions,
    name .. "/count", "float32"), name, "float32")
end

Metrics.QuantileCalibrationError = Metrics.quantile_calibration_error

local function fairness_values(graph, labels, predictions, groups, name)
  labels = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "float32", "float32", name .. "/labels_int"),
    name .. "/labels", "float32"), "float32", "float32", name .. "/labels_flat")
  predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, predictions,
    predictions.dtype or "float32", "float32", name .. "/predictions_int"),
    name .. "/predictions", "float32"), "float32", "float32",
    name .. "/predictions_flat")
  groups = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, groups,
    groups.dtype or "int32", "int32", name .. "/groups_int"), name .. "/groups",
    "int32"), "int32", "int32", name .. "/groups_flat")
  local results = {}
  for group = 0, 1 do
    local mask = tf.cast(graph, tf.equal(graph, groups, tf.constant(graph, group,
      name .. "/group_" .. group, "int32"), name .. "/mask_" .. group,
      "int32"), "bool", "float32", name .. "/mask_float_" .. group)
    local count = tf.reduce_sum(graph, mask, { 0 }, name .. "/count_" .. group,
      "float32", false)
    local predicted = tf.reduce_sum(graph, tf.mul(graph, predictions, mask,
      name .. "/predicted_product_" .. group, "float32"), { 0 },
      name .. "/predicted_" .. group, "float32", false)
    local true_positive = tf.reduce_sum(graph, tf.mul(graph, tf.mul(graph,
      labels, predictions, name .. "/tp_product_" .. group, "float32"), mask,
      name .. "/tp_mask_" .. group, "float32"), { 0 },
      name .. "/tp_" .. group, "float32", false)
    local false_positive = tf.reduce_sum(graph, tf.mul(graph, tf.mul(graph,
      tf.sub(graph, tf.constant(graph, 1, name .. "/one_fp_" .. group,
        "float32"), labels, name .. "/label_negative_" .. group, "float32"),
      predictions, name .. "/fp_product_" .. group, "float32"), mask,
      name .. "/fp_mask_" .. group, "float32"), { 0 },
      name .. "/fp_" .. group, "float32", false)
    local false_negative = tf.reduce_sum(graph, tf.mul(graph, tf.mul(graph,
      labels, tf.sub(graph, tf.constant(graph, 1, name .. "/one_fn_" .. group,
        "float32"), predictions, name .. "/prediction_negative_" .. group,
      "float32"), name .. "/fn_product_" .. group, "float32"), mask,
      name .. "/fn_mask_" .. group, "float32"), { 0 },
      name .. "/fn_" .. group, "float32", false)
    local true_negative = tf.reduce_sum(graph, tf.mul(graph, tf.mul(graph,
      tf.sub(graph, tf.constant(graph, 1, name .. "/one_tn_" .. group,
        "float32"), labels, name .. "/label_negative_tn_" .. group, "float32"),
      tf.sub(graph, tf.constant(graph, 1, name .. "/one_prediction_tn_" .. group,
        "float32"), predictions, name .. "/prediction_negative_tn_" .. group,
      "float32"), name .. "/tn_product_" .. group, "float32"), mask,
      name .. "/tn_mask_" .. group, "float32"), { 0 },
      name .. "/tn_" .. group, "float32", false)
    results[group] = {
      rate = safe_ratio(graph, predicted, count, name .. "/rate_" .. group),
      tpr = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
        false_negative, name .. "/actual_" .. group, "float32"),
        name .. "/tpr_" .. group),
      fpr = safe_ratio(graph, false_positive, tf.add(graph, false_positive,
        true_negative, name .. "/negative_" .. group, "float32"),
        name .. "/fpr_" .. group),
      ppv = safe_ratio(graph, true_positive, tf.add(graph, true_positive,
        false_positive, name .. "/predicted_positive_" .. group, "float32"),
        name .. "/ppv_" .. group),
      accuracy = safe_ratio(graph, tf.add(graph, true_positive, true_negative,
        name .. "/correct_" .. group, "float32"), count,
        name .. "/accuracy_" .. group),
      false_negative_rate = safe_ratio(graph, false_negative, tf.add(graph,
        false_negative, true_positive, name .. "/actual_fnr_" .. group,
        "float32"), name .. "/false_negative_rate_" .. group),
      negative_predictive_value = safe_ratio(graph, true_negative, tf.add(graph,
        true_negative, false_negative, name .. "/negative_actual_" .. group,
        "float32"), name .. "/negative_predictive_value_" .. group),
      treatment = safe_ratio(graph, false_negative, tf.add(graph,
        false_negative, false_positive, name .. "/treatment_errors_" .. group,
        "float32"), name .. "/treatment_" .. group),
    }
  end
  return results
end

function Metrics.demographic_parity_difference(graph, labels, predictions,
    groups, options)
  options = options or {}
  local name = options.name or "demographic_parity_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].rate, results[1].rate,
    name .. "/difference", "float32"), name, "float32")
end

Metrics.DemographicParityDifference = Metrics.demographic_parity_difference

function Metrics.equal_opportunity_difference(graph, labels, predictions,
    groups, options)
  options = options or {}
  local name = options.name or "equal_opportunity_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].tpr, results[1].tpr,
    name .. "/difference", "float32"), name, "float32")
end

Metrics.EqualOpportunityDifference = Metrics.equal_opportunity_difference

function Metrics.equalized_odds_difference(graph, labels, predictions, groups,
    options)
  options = options or {}
  local name = options.name or "equalized_odds_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  local tpr_difference = tf.abs(graph, tf.sub(graph, results[0].tpr,
    results[1].tpr, name .. "/tpr_difference", "float32"),
    name .. "/tpr_absolute", "float32")
  local fpr_difference = tf.abs(graph, tf.sub(graph, results[0].fpr,
    results[1].fpr, name .. "/fpr_difference", "float32"),
    name .. "/fpr_absolute", "float32")
  return tf.maximum(graph, tpr_difference, fpr_difference, name, "float32")
end

Metrics.EqualizedOddsDifference = Metrics.equalized_odds_difference

function Metrics.predictive_parity_difference(graph, labels, predictions,
    groups, options)
  options = options or {}
  local name = options.name or "predictive_parity_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].ppv, results[1].ppv,
    name .. "/difference", "float32"), name, "float32")
end

Metrics.PredictiveParityDifference = Metrics.predictive_parity_difference

function Metrics.disparate_impact_ratio(graph, labels, predictions, groups,
    options)
  options = options or {}
  local name = options.name or "disparate_impact_ratio"
  local results = fairness_values(graph, labels, predictions, groups, name)
  local first = safe_ratio(graph, results[0].rate, results[1].rate,
    name .. "/first")
  local second = safe_ratio(graph, results[1].rate, results[0].rate,
    name .. "/second")
  return tf.minimum(graph, first, second, name, "float32")
end

Metrics.DisparateImpactRatio = Metrics.disparate_impact_ratio

function Metrics.accuracy_parity_difference(graph, labels, predictions, groups,
    options)
  options = options or {}
  local name = options.name or "accuracy_parity_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].accuracy, results[1].accuracy,
    name .. "/difference", "float32"), name, "float32")
end

Metrics.AccuracyParityDifference = Metrics.accuracy_parity_difference

function Metrics.false_positive_rate_difference(graph, labels, predictions,
    groups, options)
  options = options or {}
  local name = options.name or "false_positive_rate_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].fpr, results[1].fpr,
    name .. "/difference", "float32"), name, "float32")
end

Metrics.FalsePositiveRateDifference = Metrics.false_positive_rate_difference

function Metrics.false_negative_rate_difference(graph, labels, predictions,
    groups, options)
  options = options or {}
  local name = options.name or "false_negative_rate_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].false_negative_rate,
    results[1].false_negative_rate, name .. "/difference", "float32"), name,
    "float32")
end

Metrics.FalseNegativeRateDifference = Metrics.false_negative_rate_difference

function Metrics.treatment_equality(graph, labels, predictions, groups, options)
  options = options or {}
  local name = options.name or "treatment_equality"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].treatment,
    results[1].treatment, name .. "/difference", "float32"), name, "float32")
end

Metrics.TreatmentEquality = Metrics.treatment_equality

function Metrics.negative_predictive_value_difference(graph, labels,
    predictions, groups, options)
  options = options or {}
  local name = options.name or "negative_predictive_value_difference"
  local results = fairness_values(graph, labels, predictions, groups, name)
  return tf.abs(graph, tf.sub(graph, results[0].negative_predictive_value,
    results[1].negative_predictive_value, name .. "/difference", "float32"),
    name, "float32")
end

Metrics.NegativePredictiveValueDifference =
  Metrics.negative_predictive_value_difference

local function keypoint_values(graph, labels, predictions, visibility, name)
  labels = tf.cast(graph, labels, labels.dtype or "float32", "float32",
    name .. "/labels")
  predictions = tf.cast(graph, predictions, predictions.dtype or "float32",
    "float32", name .. "/predictions")
  visibility = tf.cast(graph, visibility, visibility.dtype or "bool",
    "float32", name .. "/visibility")
  local difference = tf.sub(graph, predictions, labels,
    name .. "/difference", "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 2 }, name .. "/squared_sum",
    "float32", false), name .. "/distances", "float32")
  return distances, visibility
end

local function masked_mean(graph, values, mask, name)
  local numerator = tf.reduce_sum(graph, tf.mul(graph, values, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/numerator", "float32",
    false)
  local denominator = tf.reduce_sum(graph, mask, { 0, 1 },
    name .. "/denominator", "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

function Metrics.keypoint_distance(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "keypoint_distance"
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  return masked_mean(graph, distances, mask, name)
end

Metrics.KeypointDistance = Metrics.keypoint_distance

function Metrics.keypoint_accuracy(graph, labels, predictions, visibility,
    threshold, options)
  options = options or {}
  local name = options.name or "keypoint_accuracy"
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local correct = tf.cast(graph, tf.less_equal(graph, distances,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return masked_mean(graph, correct, mask, name)
end

Metrics.KeypointAccuracy = Metrics.keypoint_accuracy

function Metrics.pck(graph, labels, predictions, visibility, threshold, options)
  options = options or {}
  local name = options.name or "pck"
  local scale = options.scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error(name .. " scale must be positive", 3)
  end
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local normalized = tf.div(graph, distances, tf.constant(graph, scale,
    name .. "/scale", "float32"), name .. "/normalized", "float32")
  local correct = tf.cast(graph, tf.less_equal(graph, normalized,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return masked_mean(graph, correct, mask, name)
end

Metrics.PCK = Metrics.pck

function Metrics.visible_keypoint_ratio(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "visible_keypoint_ratio"
  local _, mask = keypoint_values(graph, labels, predictions, visibility,
    name)
  return tf.reduce_mean(graph, mask, { 0, 1 }, name, "float32", false)
end

Metrics.VisibleKeypointRatio = Metrics.visible_keypoint_ratio

function Metrics.keypoint_recall_at_threshold(graph, labels, predictions,
    visibility, threshold, options)
  options = options or {}
  local name = options.name or "keypoint_recall_at_threshold"
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local correct = tf.cast(graph, tf.less_equal(graph, distances,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  local hits = tf.reduce_sum(graph, tf.mul(graph, correct, mask,
    name .. "/hits_product", "float32"), { 0 }, name .. "/hits", "float32",
    false)
  local visible = tf.reduce_sum(graph, mask, { 0 }, name .. "/visible",
    "float32", false)
  visible = tf.maximum(graph, visible, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_visible", "float32")
  local recall = tf.div(graph, hits, visible, name .. "/per_keypoint",
    "float32")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.KeypointRecallAtThreshold = Metrics.keypoint_recall_at_threshold

function Metrics.nme(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "nme"
  local scale = options.scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error(name .. " scale must be positive", 3)
  end
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local normalized = tf.div(graph, distances, tf.constant(graph, scale,
    name .. "/scale", "float32"), name .. "/normalized", "float32")
  return masked_mean(graph, normalized, mask, name)
end

Metrics.NME = Metrics.nme

function Metrics.keypoint_failure_rate(graph, labels, predictions, visibility,
    threshold, options)
  options = options or {}
  local name = options.name or "keypoint_failure_rate"
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local failed = tf.cast(graph, tf.greater(graph, distances,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/failed")
  return masked_mean(graph, failed, mask, name)
end

Metrics.KeypointFailureRate = Metrics.keypoint_failure_rate

function Metrics.per_keypoint_error(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "per_keypoint_error"
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local numerator = tf.reduce_sum(graph, tf.mul(graph, distances, mask,
    name .. "/product", "float32"), { 0 }, name .. "/numerator", "float32",
    false)
  local denominator = tf.reduce_sum(graph, mask, { 0 }, name .. "/denominator",
    "float32", false)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name, "float32")
end

Metrics.PerKeypointError = Metrics.per_keypoint_error

function Metrics.oks(graph, labels, predictions, visibility, options)
  options = options or {}
  local name = options.name or "oks"
  local scale = options.scale or 1
  if type(scale) ~= "number" or scale <= 0 then
    error(name .. " scale must be positive", 3)
  end
  local distances, mask = keypoint_values(graph, labels, predictions,
    visibility, name)
  local denominator = tf.mul(graph, tf.constant(graph, 2 * scale * scale,
    name .. "/scale_denominator", "float32"), tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/twice_scale", "float32")
  local exponent = tf.div(graph, tf.square(graph, distances,
    name .. "/distance_squared", "float32"), denominator, name .. "/exponent",
    "float32")
  local similarity = tf.exp(graph, tf.mul(graph, exponent,
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/negative", "float32"), name .. "/similarity", "float32")
  return masked_mean(graph, similarity, mask, name)
end

Metrics.OKS = Metrics.oks

function Metrics.visible_keypoint_count(graph, labels, predictions, visibility,
    options)
  options = options or {}
  local name = options.name or "visible_keypoint_count"
  local _, mask = keypoint_values(graph, labels, predictions, visibility,
    name)
  return tf.reduce_sum(graph, mask, { 0, 1 }, name, "float32", false)
end

Metrics.VisibleKeypointCount = Metrics.visible_keypoint_count

local function depth_metric_values(graph, target, prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, target,
    target.dtype or "float32", "float32", name .. "/target_int"),
    name .. "/target", "float32"), "float32", "float32", name .. "/target_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    prediction, prediction.dtype or "float32", "float32",
    name .. "/prediction_int"), name .. "/prediction", "float32"), "float32",
    "float32", name .. "/prediction_flat")
  local safe_targets = tf.maximum(graph, targets, tf.constant(graph, 1e-7,
    name .. "/target_epsilon", "float32"), name .. "/target_safe", "float32")
  local difference = tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
  return targets, predictions, safe_targets, difference
end

function Metrics.abs_relative_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "abs_relative_error"
  local _, _, safe_targets, difference = depth_metric_values(graph, target,
    prediction, name)
  local relative = tf.div(graph, tf.abs(graph, difference,
    name .. "/absolute", "float32"), safe_targets, name .. "/relative",
    "float32")
  return tf.reduce_mean(graph, relative, { 0 }, name, "float32", false)
end

Metrics.AbsRelativeError = Metrics.abs_relative_error

function Metrics.squared_relative_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "squared_relative_error"
  local _, _, safe_targets, difference = depth_metric_values(graph, target,
    prediction, name)
  local relative = tf.div(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), safe_targets, name .. "/relative",
    "float32")
  return tf.reduce_mean(graph, relative, { 0 }, name, "float32", false)
end

Metrics.SquaredRelativeError = Metrics.squared_relative_error

function Metrics.depth_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "depth_rmse"
  local _, _, _, difference = depth_metric_values(graph, target, prediction,
    name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.DepthRMSE = Metrics.depth_rmse

function Metrics.depth_log_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "depth_log_rmse"
  local targets, predictions = depth_metric_values(graph, target, prediction,
    name)
  local target_log = tf.log(graph, tf.maximum(graph, targets,
    tf.constant(graph, 1e-7, name .. "/log_target_epsilon", "float32"),
    name .. "/log_target_safe", "float32"), name .. "/target_log", "float32")
  local prediction_log = tf.log(graph, tf.maximum(graph, predictions,
    tf.constant(graph, 1e-7, name .. "/log_prediction_epsilon", "float32"),
    name .. "/log_prediction_safe", "float32"), name .. "/prediction_log",
    "float32")
  local difference = tf.sub(graph, prediction_log, target_log,
    name .. "/log_difference", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.DepthLogRMSE = Metrics.depth_log_rmse

function Metrics.depth_accuracy(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "depth_accuracy"
  local threshold = options.threshold or 1.25
  local targets, predictions = depth_metric_values(graph, target, prediction,
    name)
  local forward = tf.div(graph, predictions, targets, name .. "/forward",
    "float32")
  local backward = tf.div(graph, targets, predictions, name .. "/backward",
    "float32")
  local ratio = tf.maximum(graph, forward, backward, name .. "/ratio",
    "float32")
  local correct = tf.cast(graph, tf.less_equal(graph, ratio,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.DepthAccuracy = Metrics.depth_accuracy

local function flow_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function flow_values(graph, target, prediction, name)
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
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine", "float32")
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_max", "float32")
  return endpoint, target_norm, prediction_norm, cosine
end

function Metrics.endpoint_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "endpoint_error"
  local endpoint = flow_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, endpoint, { 0 }, name, "float32", false)
end

Metrics.EndpointError = Metrics.endpoint_error

function Metrics.angular_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "angular_error"
  local _, _, _, cosine = flow_values(graph, target, prediction, name)
  local angle = flow_acos(graph, cosine, name .. "/angle")
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Metrics.AngularError = Metrics.angular_error

function Metrics.flow_magnitude_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "flow_magnitude_error"
  local _, target_norm, prediction_norm = flow_values(graph, target,
    prediction, name)
  local difference = tf.abs(graph, tf.sub(graph, prediction_norm, target_norm,
    name .. "/magnitude_difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.FlowMagnitudeError = Metrics.flow_magnitude_error

function Metrics.flow_outlier_rate(graph, target, prediction, threshold, options)
  options = options or {}
  local name = options.name or "flow_outlier_rate"
  local endpoint = flow_values(graph, target, prediction, name)
  local outlier = tf.cast(graph, tf.greater(graph, endpoint,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/outlier")
  return tf.reduce_mean(graph, outlier, { 0 }, name, "float32", false)
end

Metrics.FlowOutlierRate = Metrics.flow_outlier_rate

function Metrics.flow_accuracy(graph, target, prediction, threshold, options)
  options = options or {}
  local name = options.name or "flow_accuracy"
  local endpoint = flow_values(graph, target, prediction, name)
  local correct = tf.cast(graph, tf.less_equal(graph, endpoint,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.FlowAccuracy = Metrics.flow_accuracy

local function pointcloud_metric_values(graph, target, prediction, name)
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
  local aligned = tf.abs(graph, tf.sub(graph, prediction, target,
    name .. "/aligned_difference", "float32"), name .. "/aligned", "float32")
  return target_min, prediction_min, aligned
end

function Metrics.chamfer_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "chamfer_distance"
  local target_min, prediction_min = pointcloud_metric_values(graph, target,
    prediction, name)
  local total = tf.add(graph, tf.reduce_mean(graph, target_min, { 0 },
    name .. "/target_mean", "float32", false), tf.reduce_mean(graph,
    prediction_min, { 0 }, name .. "/prediction_mean", "float32", false),
    name .. "/total", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.ChamferDistance = Metrics.chamfer_distance

function Metrics.nearest_neighbor_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "nearest_neighbor_accuracy"
  local _, prediction_min = pointcloud_metric_values(graph, target, prediction,
    name)
  local correct = tf.cast(graph, tf.less_equal(graph, prediction_min,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.NearestNeighborAccuracy = Metrics.nearest_neighbor_accuracy

function Metrics.pointcloud_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "pointcloud_rmse"
  local _, _, aligned = pointcloud_metric_values(graph, target, prediction,
    name)
  local mean = tf.reduce_mean(graph, tf.square(graph, aligned,
    name .. "/aligned_squared", "float32"), { 0, 1 }, name .. "/mean",
    "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.PointCloudRMSE = Metrics.pointcloud_rmse

function Metrics.pointcloud_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "pointcloud_mae"
  local _, _, aligned = pointcloud_metric_values(graph, target, prediction,
    name)
  return tf.reduce_mean(graph, aligned, { 0, 1 }, name, "float32", false)
end

Metrics.PointCloudMAE = Metrics.pointcloud_mae

function Metrics.pointcloud_outlier_rate(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "pointcloud_outlier_rate"
  local _, prediction_min = pointcloud_metric_values(graph, target, prediction,
    name)
  local outlier = tf.cast(graph, tf.greater(graph, prediction_min,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/outlier")
  return tf.reduce_mean(graph, outlier, { 0 }, name, "float32", false)
end

Metrics.PointCloudOutlierRate = Metrics.pointcloud_outlier_rate

local function pose_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

function Metrics.translation_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "translation_error"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_sum", "float32",
    false), name, "float32")
end

Metrics.TranslationError = Metrics.translation_error

function Metrics.rotation_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_error"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local dot = tf.reduce_sum(graph, tf.mul(graph, targets, predictions,
    name .. "/dot_product", "float32"), { 0, 1 }, name .. "/dot", "float32",
    false)
  local cosine = tf.div(graph, tf.sub(graph, dot, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_offset", "float32"),
    tf.constant(graph, 2, name .. "/two", "float32"), name .. "/cosine",
    "float32")
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/cosine_max", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return pose_acos(graph, cosine, name)
end

Metrics.RotationError = Metrics.rotation_error

function Metrics.pose_error(graph, target_translation, predicted_translation,
    target_rotation, predicted_rotation, options)
  options = options or {}
  local name = options.name or "pose_error"
  local translation = Metrics.translation_error(graph, target_translation,
    predicted_translation, { name = name .. "/translation" })
  local rotation = Metrics.rotation_error(graph, target_rotation,
    predicted_rotation, { name = name .. "/rotation" })
  return tf.add(graph, translation, rotation, name, "float32")
end

Metrics.PoseError = Metrics.pose_error

function Metrics.scale_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "scale_error"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.ScaleError = Metrics.scale_error

function Metrics.registration_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "registration_accuracy"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local errors = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 1 }, name .. "/squared_sum",
    "float32", false), name .. "/errors", "float32")
  local correct = tf.cast(graph, tf.less_equal(graph, errors,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.RegistrationAccuracy = Metrics.registration_accuracy

local function normal_values(graph, target, prediction, name)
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
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine", "float32")
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_max", "float32")
  local angle = flow_acos(graph, cosine, name .. "/angle")
  local difference = tf.sub(graph, prediction, target, name .. "/difference",
    "float32")
  return angle, difference
end

function Metrics.normal_angular_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_angular_error"
  local angle = normal_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Metrics.NormalAngularError = Metrics.normal_angular_error

function Metrics.normal_accuracy(graph, target, prediction, threshold, options)
  options = options or {}
  local name = options.name or "normal_accuracy"
  local angle = normal_values(graph, target, prediction, name)
  local correct = tf.cast(graph, tf.less_equal(graph, angle,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.NormalAccuracy = Metrics.normal_accuracy

function Metrics.normal_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_rmse"
  local _, difference = normal_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.NormalRMSE = Metrics.normal_rmse

function Metrics.normal_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "normal_mae"
  local _, difference = normal_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, tf.abs(graph, difference,
    name .. "/absolute", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.NormalMAE = Metrics.normal_mae

function Metrics.normal_outlier_rate(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "normal_outlier_rate"
  local angle = normal_values(graph, target, prediction, name)
  local outlier = tf.cast(graph, tf.greater(graph, angle,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/outlier")
  return tf.reduce_mean(graph, outlier, { 0 }, name, "float32", false)
end

Metrics.NormalOutlierRate = Metrics.normal_outlier_rate

local function mesh_vertex(graph, faces, index, suffix, name)
  local selected = tf.gather(graph, faces, tf.constant(graph, { index },
    name .. "/index_" .. suffix, "int32"), 1, name .. "/selected_" .. suffix,
    "float32", "int32")
  return tf.reshape(graph, selected, { -1, 3 }, name .. "/vertex_" .. suffix,
    "float32")
end

local function mesh_edge_lengths(graph, vertices, faces, name)
  vertices = tf.cast(graph, vertices, vertices.dtype or "float32", "float32",
    name .. "/vertices")
  faces = tf.cast(graph, faces, faces.dtype or "int32", "int32",
    name .. "/faces")
  local gathered = tf.gather(graph, vertices, faces, 0, name .. "/gather",
    "float32", "int32")
  local first = mesh_vertex(graph, gathered, 0, "first", name)
  local second = mesh_vertex(graph, gathered, 1, "second", name)
  local third = mesh_vertex(graph, gathered, 2, "third", name)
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

local function mesh_face_areas(graph, lengths, name)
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

function Metrics.mesh_edge_length(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_edge_length"
  local lengths = mesh_edge_lengths(graph, vertices, faces, name)
  return tf.reduce_mean(graph, lengths, { 0, 1 }, name, "float32", false)
end

Metrics.MeshEdgeLength = Metrics.mesh_edge_length

function Metrics.mesh_face_area(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_face_area"
  local lengths = mesh_edge_lengths(graph, vertices, faces, name)
  local areas = mesh_face_areas(graph, lengths, name)
  return tf.reduce_mean(graph, areas, { 0, 1 }, name, "float32", false)
end

Metrics.MeshFaceArea = Metrics.mesh_face_area

function Metrics.mesh_face_perimeter(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_face_perimeter"
  local lengths = mesh_edge_lengths(graph, vertices, faces, name)
  return tf.reduce_mean(graph, tf.reduce_sum(graph, lengths, { 1 },
    name .. "/perimeters", "float32", false), { 0 }, name, "float32", false)
end

Metrics.MeshFacePerimeter = Metrics.mesh_face_perimeter

function Metrics.mesh_triangle_aspect_ratio(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_triangle_aspect_ratio"
  local lengths = mesh_edge_lengths(graph, vertices, faces, name)
  local maximum = tf.reduce_max(graph, lengths, { 1 },
    name .. "/maximum", "float32", false)
  local minimum = tf.maximum(graph, tf.reduce_min(graph, lengths, { 1 },
    name .. "/minimum", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_minimum", "float32")
  return tf.reduce_mean(graph, tf.div(graph, maximum, minimum,
    name .. "/ratios", "float32"), { 0 }, name, "float32", false)
end

Metrics.MeshTriangleAspectRatio = Metrics.mesh_triangle_aspect_ratio

function Metrics.mesh_surface_area(graph, vertices, faces, options)
  options = options or {}
  local name = options.name or "mesh_surface_area"
  local lengths = mesh_edge_lengths(graph, vertices, faces, name)
  local areas = mesh_face_areas(graph, lengths, name)
  return tf.reduce_sum(graph, areas, { 0, 1 }, name, "float32", false)
end

Metrics.MeshSurfaceArea = Metrics.mesh_surface_area

local function box3d_metric_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function box3d_metric_components(graph, boxes, name)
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

function Metrics.box3d_center_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_distance"
  local target_centers = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 1 },
    name .. "/squared_sum", "float32", false), name .. "/distances",
    "float32")
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Metrics.Box3DCenterDistance = Metrics.box3d_center_distance

function Metrics.box3d_size_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_size_rmse"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_sizes, target_sizes,
    name .. "/difference", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.Box3DSizeRMSE = Metrics.box3d_size_rmse

function Metrics.box3d_heading_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_heading_error"
  local _, _, target_heading = box3d_metric_components(graph, target,
    name .. "/target")
  local _, _, prediction_heading = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_heading, target_heading,
    name .. "/difference", "float32")
  local desc = graph:new_operation("Cos", name .. "/cosine")
  desc:add_input(difference)
  desc:set_type("T", "float32")
  local heading_cosine = desc:finish()
  local clamped = tf.maximum(graph, tf.minimum(graph, heading_cosine,
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/minimum",
    "float32"), tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/clamped", "float32")
  local angle = box3d_metric_acos(graph, clamped, name .. "/angle")
  return tf.reduce_mean(graph, angle, { 0 }, name, "float32", false)
end

Metrics.Box3DHeadingError = Metrics.box3d_heading_error

function Metrics.box3d_volume_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_volume_error"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  local difference = tf.abs(graph, tf.sub(graph, prediction_volume,
    target_volume, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.Box3DVolumeError = Metrics.box3d_volume_error

function Metrics.box3d_iou(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou"
  local target_centers, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers, prediction_sizes = box3d_metric_components(graph,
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
    name .. "/difference", "float32"), tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/overlap", "float32")
  local intersection = tf.reduce_prod(graph, overlap, { 1 },
    name .. "/intersection", "float32", false)
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  local union = tf.sub(graph, tf.add(graph, target_volume, prediction_volume,
    name .. "/volume_sum", "float32"), intersection, name .. "/union",
    "float32")
  union = tf.maximum(graph, union, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_union", "float32")
  local iou = tf.div(graph, intersection, union, name .. "/iou", "float32")
  return tf.reduce_mean(graph, iou, { 0 }, name, "float32", false)
end

Metrics.Box3DIoU = Metrics.box3d_iou

local function box3d_size_axis(graph, sizes, index, name)
  return tf.gather(graph, sizes, tf.constant(graph, { index },
    name .. "/index", "int32"), 1, name .. "/axis", "float32", "int32")
end

local function box3d_surface_area(graph, sizes, name)
  local width = box3d_size_axis(graph, sizes, 0, name .. "/width")
  local length = box3d_size_axis(graph, sizes, 1, name .. "/length")
  local height = box3d_size_axis(graph, sizes, 2, name .. "/height")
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

function Metrics.box3d_surface_area_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_surface_area_error"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local target_area = box3d_surface_area(graph, target_sizes,
    name .. "/target")
  local prediction_area = box3d_surface_area(graph, prediction_sizes,
    name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, prediction_area, target_area,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Metrics.Box3DSurfaceAreaError = Metrics.box3d_surface_area_error

function Metrics.box3d_diagonal_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diagonal_error"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local target_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target_sizes, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_diagonal",
    "float32")
  local prediction_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(
    graph, prediction_sizes, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false),
    name .. "/prediction_diagonal", "float32")
  local difference = tf.abs(graph, tf.sub(graph, prediction_diagonal,
    target_diagonal, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.Box3DDiagonalError = Metrics.box3d_diagonal_error

function Metrics.box3d_aspect_ratio_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_aspect_ratio_error"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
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
  local difference = tf.abs(graph, tf.sub(graph, prediction_ratio,
    target_ratio, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.Box3DAspectRatioError = Metrics.box3d_aspect_ratio_error

function Metrics.box3d_center_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_rmse"
  local target_centers = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.Box3DCenterRMSE = Metrics.box3d_center_rmse

function Metrics.box3d_size_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_size_mae"
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, prediction_sizes,
    target_sizes, name .. "/difference", "float32"), name .. "/absolute",
    "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Metrics.Box3DSizeMAE = Metrics.box3d_size_mae

local function box3d_accuracy(graph, values, threshold, name)
  local correct = tf.cast(graph, tf.less_equal(graph, values,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

local function box3d_accuracy_high(graph, values, threshold, name)
  local correct = tf.cast(graph, tf.greater_equal(graph, values,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

local function box3d_center_distances(graph, target, prediction, name)
  local target_centers = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_centers, target_centers,
    name .. "/difference", "float32")
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 1 }, name .. "/squared_sum", "float32",
    false), name .. "/distances", "float32")
end

local function box3d_size_errors(graph, target, prediction, name)
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_sizes, target_sizes,
    name .. "/difference", "float32")
  return tf.sqrt(graph, tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 1 }, name .. "/mean", "float32", false),
    name .. "/sizes", "float32")
end

local function box3d_heading_errors(graph, target, prediction, name)
  local _, _, target_heading = box3d_metric_components(graph, target,
    name .. "/target")
  local _, _, prediction_heading = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, prediction_heading, target_heading,
    name .. "/difference", "float32")
  local desc = graph:new_operation("Cos", name .. "/cosine")
  desc:add_input(difference)
  desc:set_type("T", "float32")
  local heading_cosine = desc:finish()
  local clamped = tf.maximum(graph, tf.minimum(graph, heading_cosine,
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/minimum",
    "float32"), tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/clamped", "float32")
  return box3d_metric_acos(graph, clamped, name .. "/angle")
end

local function box3d_volume_errors(graph, target, prediction, name)
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  return tf.abs(graph, tf.sub(graph, prediction_volume, target_volume,
    name .. "/difference", "float32"), name .. "/errors", "float32")
end

local function box3d_diagonal_errors(graph, target, prediction, name)
  local _, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local _, prediction_sizes = box3d_metric_components(graph, prediction,
    name .. "/prediction")
  local target_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    target_sizes, name .. "/target_squared", "float32"), { 1 },
    name .. "/target_sum", "float32", false), name .. "/target_diagonal",
    "float32")
  local prediction_diagonal = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(
    graph, prediction_sizes, name .. "/prediction_squared", "float32"), { 1 },
    name .. "/prediction_sum", "float32", false),
    name .. "/prediction_diagonal", "float32")
  return tf.abs(graph, tf.sub(graph, prediction_diagonal, target_diagonal,
    name .. "/difference", "float32"), name .. "/errors", "float32")
end

function Metrics.box3d_center_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_center_accuracy"
  local distances = box3d_center_distances(graph, target, prediction, name)
  return box3d_accuracy(graph, distances, threshold, name)
end

Metrics.Box3DCenterAccuracy = Metrics.box3d_center_accuracy

function Metrics.box3d_size_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_size_accuracy"
  local errors = box3d_size_errors(graph, target, prediction, name)
  return box3d_accuracy(graph, errors, threshold, name)
end

Metrics.Box3DSizeAccuracy = Metrics.box3d_size_accuracy

function Metrics.box3d_heading_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_heading_accuracy"
  local errors = box3d_heading_errors(graph, target, prediction, name)
  return box3d_accuracy(graph, errors, threshold, name)
end

Metrics.Box3DHeadingAccuracy = Metrics.box3d_heading_accuracy

function Metrics.box3d_volume_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_volume_accuracy"
  local errors = box3d_volume_errors(graph, target, prediction, name)
  return box3d_accuracy(graph, errors, threshold, name)
end

Metrics.Box3DVolumeAccuracy = Metrics.box3d_volume_accuracy

function Metrics.box3d_diagonal_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_diagonal_accuracy"
  local errors = box3d_diagonal_errors(graph, target, prediction, name)
  return box3d_accuracy(graph, errors, threshold, name)
end

Metrics.Box3DDiagonalAccuracy = Metrics.box3d_diagonal_accuracy

local function box3d_iou_values(graph, target, prediction, name)
  local target_centers, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers, prediction_sizes = box3d_metric_components(graph,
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
    name .. "/difference", "float32"), tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/overlap", "float32")
  local intersection = tf.reduce_prod(graph, overlap, { 1 },
    name .. "/intersection", "float32", false)
  local target_volume = tf.reduce_prod(graph, target_sizes, { 1 },
    name .. "/target_volume", "float32", false)
  local prediction_volume = tf.reduce_prod(graph, prediction_sizes, { 1 },
    name .. "/prediction_volume", "float32", false)
  local union = tf.sub(graph, tf.add(graph, target_volume, prediction_volume,
    name .. "/volume_sum", "float32"), intersection, name .. "/union",
    "float32")
  union = tf.maximum(graph, union, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_union", "float32")
  return tf.div(graph, intersection, union, name .. "/iou_values", "float32")
end

function Metrics.box3d_iou_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_iou_accuracy"
  local values = box3d_iou_values(graph, target, prediction, name)
  local correct = tf.cast(graph, tf.greater_equal(graph, values,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.Box3DIoUAccuracy = Metrics.box3d_iou_accuracy

function Metrics.box3d_iou_outlier_rate(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_iou_outlier_rate"
  local values = box3d_iou_values(graph, target, prediction, name)
  local outlier = tf.cast(graph, tf.less(graph, values,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/outlier")
  return tf.reduce_mean(graph, outlier, { 0 }, name, "float32", false)
end

Metrics.Box3DIoUOutlierRate = Metrics.box3d_iou_outlier_rate

function Metrics.box3d_iou_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_mae"
  local values = box3d_iou_values(graph, target, prediction, name)
  local errors = tf.abs(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), values, name .. "/error", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_mean(graph, errors, { 0 }, name, "float32", false)
end

Metrics.Box3DIoUMAE = Metrics.box3d_iou_mae

function Metrics.box3d_iou_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_rmse"
  local values = box3d_iou_values(graph, target, prediction, name)
  local errors = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), values, name .. "/error", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, errors,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.Box3DIoURMSE = Metrics.box3d_iou_rmse

function Metrics.box3d_iou_min(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_min"
  local values = box3d_iou_values(graph, target, prediction, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DIoUMin = Metrics.box3d_iou_min

function Metrics.box3d_iou_max(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_max"
  local values = box3d_iou_values(graph, target, prediction, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DIoUMax = Metrics.box3d_iou_max

function Metrics.box3d_iou_variance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_variance"
  local values = box3d_iou_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/variance_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.Box3DIoUVariance = Metrics.box3d_iou_variance

function Metrics.box3d_iou_std(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_iou_std"
  local variance = Metrics.box3d_iou_variance(graph, target, prediction,
    { name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.Box3DIoUStd = Metrics.box3d_iou_std

function Metrics.box3d_center_distance_max(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_center_distance_max"
  local distances = box3d_center_distances(graph, target, prediction, name)
  return tf.reduce_max(graph, distances, { 0 }, name, "float32", false)
end

Metrics.Box3DCenterDistanceMax = Metrics.box3d_center_distance_max

function Metrics.box3d_size_error_max(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_size_error_max"
  local errors = box3d_size_errors(graph, target, prediction, name)
  return tf.reduce_max(graph, errors, { 0 }, name, "float32", false)
end

Metrics.Box3DSizeErrorMax = Metrics.box3d_size_error_max

local function box3d_metric_overlap_terms(graph, target, prediction, name)
  local target_centers, target_sizes = box3d_metric_components(graph, target,
    name .. "/target")
  local prediction_centers, prediction_sizes = box3d_metric_components(graph,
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
  local diagonal_squared = tf.reduce_sum(graph, tf.square(graph,
    enclosing_size, name .. "/enclosing_squared", "float32"), { 1 },
    name .. "/enclosing_squared_sum", "float32", false)
  return intersection, union, enclosing_volume, center_squared, diagonal_squared
end

local function box3d_safe_ratio(graph, numerator, denominator, name)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_denominator", "float32")
  return tf.div(graph, numerator, denominator, name .. "/ratio", "float32")
end

local function box3d_giou_values(graph, target, prediction, name)
  local intersection, union, enclosing = box3d_metric_overlap_terms(graph,
    target, prediction, name)
  local iou = box3d_safe_ratio(graph, intersection, union, name .. "/iou")
  local enclosing_ratio = box3d_safe_ratio(graph, tf.sub(graph, enclosing,
    union, name .. "/difference", "float32"), enclosing, name .. "/enclosing")
  return tf.sub(graph, iou, enclosing_ratio, name .. "/giou", "float32")
end

local function box3d_diou_values(graph, target, prediction, name)
  local intersection, union, _, center_squared, diagonal_squared =
    box3d_metric_overlap_terms(graph, target, prediction, name)
  local iou = box3d_safe_ratio(graph, intersection, union, name .. "/iou")
  local distance_ratio = box3d_safe_ratio(graph, center_squared,
    diagonal_squared, name .. "/distance")
  return tf.sub(graph, iou, distance_ratio, name .. "/diou", "float32")
end

function Metrics.box3d_giou(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_giou"
  local values = box3d_giou_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DGIoU = Metrics.box3d_giou

function Metrics.box3d_diou(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diou"
  local values = box3d_diou_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DDIoU = Metrics.box3d_diou

function Metrics.box3d_giou_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_giou_accuracy"
  local values = box3d_giou_values(graph, target, prediction, name)
  return box3d_accuracy_high(graph, values, threshold, name)
end

Metrics.Box3DGIoUAccuracy = Metrics.box3d_giou_accuracy

function Metrics.box3d_diou_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "box3d_diou_accuracy"
  local values = box3d_diou_values(graph, target, prediction, name)
  return box3d_accuracy_high(graph, values, threshold, name)
end

Metrics.Box3DDIoUAccuracy = Metrics.box3d_diou_accuracy

function Metrics.box3d_diou_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diou_mae"
  local values = box3d_diou_values(graph, target, prediction, name)
  local errors = tf.abs(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), values, name .. "/error", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_mean(graph, errors, { 0 }, name, "float32", false)
end

Metrics.Box3DDIoUMAE = Metrics.box3d_diou_mae

function Metrics.box3d_giou_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_giou_mae"
  local values = box3d_giou_values(graph, target, prediction, name)
  local errors = tf.abs(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", "float32"), values, name .. "/error", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_mean(graph, errors, { 0 }, name, "float32", false)
end

Metrics.Box3DGIoUMAE = Metrics.box3d_giou_mae

function Metrics.box3d_giou_min(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_giou_min"
  local values = box3d_giou_values(graph, target, prediction, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DGIoUMin = Metrics.box3d_giou_min

function Metrics.box3d_diou_min(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diou_min"
  local values = box3d_diou_values(graph, target, prediction, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.Box3DDIoUMin = Metrics.box3d_diou_min

local function box3d_metric_std(graph, values, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/std_difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name .. "/std", "float32")
end

function Metrics.box3d_giou_std(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_giou_std"
  local values = box3d_giou_values(graph, target, prediction, name)
  return box3d_metric_std(graph, values, name)
end

Metrics.Box3DGIoUStd = Metrics.box3d_giou_std

function Metrics.box3d_diou_std(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "box3d_diou_std"
  local values = box3d_diou_values(graph, target, prediction, name)
  return box3d_metric_std(graph, values, name)
end

Metrics.Box3DDIoUStd = Metrics.box3d_diou_std

local function rotation_matrices(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return target, prediction
end

function Metrics.rotation_matrix_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_matrix_rmse"
  local targets, predictions = rotation_matrices(graph, target, prediction,
    name)
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.RotationMatrixRMSE = Metrics.rotation_matrix_rmse

function Metrics.rotation_matrix_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "rotation_matrix_mae"
  local targets, predictions = rotation_matrices(graph, target, prediction,
    name)
  local difference = tf.abs(graph, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Metrics.RotationMatrixMAE = Metrics.rotation_matrix_mae

function Metrics.rotation_orthogonality_error(graph, rotation, options)
  options = options or {}
  local name = options.name or "rotation_orthogonality_error"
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

Metrics.RotationOrthogonalityError = Metrics.rotation_orthogonality_error

local function rotation_determinant(graph, rotation, name)
  local matrix = tf.cast(graph, rotation, rotation.dtype or "float32",
    "float32", name .. "/rotation")
  local flat = tf.reshape(graph, matrix, { 9 }, name .. "/flat", "float32")
  local function entry(index, suffix)
    return tf.gather(graph, flat, tf.constant(graph, index, name .. "/index_" .. suffix,
      "int32"), 0, name .. "/entry_" .. suffix, "float32", "int32")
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
  return tf.add(graph, tf.sub(graph, first, second, name .. "/first_minus_second",
    "float32"), third, name .. "/determinant", "float32")
end

function Metrics.rotation_determinant_error(graph, rotation, options)
  options = options or {}
  local name = options.name or "rotation_determinant_error"
  local determinant = rotation_determinant(graph, rotation, name)
  return tf.abs(graph, tf.sub(graph, determinant, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/difference", "float32"), name,
    "float32")
end

Metrics.RotationDeterminantError = Metrics.rotation_determinant_error

function Metrics.rotation_determinant_accuracy(graph, rotation, threshold,
    options)
  options = options or {}
  local name = options.name or "rotation_determinant_accuracy"
  local determinant = rotation_determinant(graph, rotation, name)
  local error_value = tf.abs(graph, tf.sub(graph, determinant,
    tf.constant(graph, 1, name .. "/one", "float32"), name .. "/difference",
    "float32"), name .. "/error", "float32")
  return tf.cast(graph, tf.less_equal(graph, error_value, tf.constant(graph,
    threshold, name .. "/threshold", "float32"), name .. "/within", "float32"),
    "bool", "float32", name, "float32")
end

Metrics.RotationDeterminantAccuracy = Metrics.rotation_determinant_accuracy

local function quaternion_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

local function quaternion_values(graph, target, prediction, name)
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
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  cosine = tf.minimum(graph, tf.abs(graph, cosine, name .. "/absolute",
    "float32"), tf.constant(graph, 1, name .. "/one", "float32"),
    name .. "/clamped", "float32")
  local angle = tf.mul(graph, quaternion_acos(graph, cosine, name .. "/angle"),
    tf.constant(graph, 2, name .. "/two", "float32"), name .. "/angular_error",
    "float32")
  return angle, cosine, target_norm, prediction_norm, dot
end

function Metrics.quaternion_angular_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_angular_error"
  local angles = quaternion_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, angles, { 0 }, name, "float32", false)
end

Metrics.QuaternionAngularError = Metrics.quaternion_angular_error

function Metrics.quaternion_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_distance"
  local _, cosine = quaternion_values(graph, target, prediction, name)
  local distances = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_distance", "float32"), cosine, name .. "/distances",
    "float32")
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Metrics.QuaternionDistance = Metrics.quaternion_distance

function Metrics.quaternion_norm_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_norm_error"
  local _, _, target_norm, prediction_norm = quaternion_values(graph, target,
    prediction, name)
  local target_error = tf.abs(graph, tf.sub(graph, target_norm,
    tf.constant(graph, 1, name .. "/one_target", "float32"),
    name .. "/target_difference", "float32"), name .. "/target_absolute",
    "float32")
  local prediction_error = tf.abs(graph, tf.sub(graph, prediction_norm,
    tf.constant(graph, 1, name .. "/one_prediction", "float32"),
    name .. "/prediction_difference", "float32"),
    name .. "/prediction_absolute", "float32")
  local total = tf.reduce_mean(graph, tf.add(graph, target_error,
    prediction_error, name .. "/sum", "float32"), { 0 }, name .. "/total",
    "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.QuaternionNormError = Metrics.quaternion_norm_error

function Metrics.quaternion_accuracy(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "quaternion_accuracy"
  local angles = quaternion_values(graph, target, prediction, name)
  local correct = tf.cast(graph, tf.less_equal(graph, angles,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.QuaternionAccuracy = Metrics.quaternion_accuracy

function Metrics.quaternion_dot(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "quaternion_dot"
  local _, _, _, _, dot = quaternion_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, dot, { 0 }, name, "float32", false)
end

Metrics.QuaternionDot = Metrics.quaternion_dot

local function signal_values(graph, signal, name)
  return tf.cast(graph, Ops.flatten(graph, tf.cast(graph, signal,
    signal.dtype or "float32", "float32", name .. "/signal_int"),
    name .. "/signal", "float32"), "float32", "float32",
    name .. "/signal_flat")
end

function Metrics.signal_energy(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_energy"
  local values = signal_values(graph, signal, name)
  return tf.reduce_sum(graph, tf.square(graph, values, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.SignalEnergy = Metrics.signal_energy

function Metrics.root_mean_square(graph, signal, options)
  options = options or {}
  local name = options.name or "root_mean_square"
  local values = signal_values(graph, signal, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.RootMeanSquare = Metrics.root_mean_square

function Metrics.crest_factor(graph, signal, options)
  options = options or {}
  local name = options.name or "crest_factor"
  local values = signal_values(graph, signal, name)
  local peak = tf.reduce_max(graph, tf.abs(graph, values,
    name .. "/absolute", "float32"), { 0 }, name .. "/peak", "float32", false)
  local rms = Metrics.root_mean_square(graph, signal, { name = name .. "/rms" })
  rms = tf.maximum(graph, rms, tf.constant(graph, 1e-12, name .. "/epsilon",
    "float32"), name .. "/safe_rms", "float32")
  return tf.div(graph, peak, rms, name, "float32")
end

Metrics.CrestFactor = Metrics.crest_factor

function Metrics.rms_error(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "rms_error"
  local clean_values = signal_values(graph, clean, name .. "/clean")
  local noisy_values = signal_values(graph, noisy, name .. "/noisy")
  local difference = tf.sub(graph, noisy_values, clean_values,
    name .. "/difference", "float32")
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.RMSError = Metrics.rms_error

function Metrics.signal_to_noise_ratio(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_to_noise_ratio"
  local clean_values = signal_values(graph, clean, name .. "/clean")
  local noisy_values = signal_values(graph, noisy, name .. "/noisy")
  local clean_energy = tf.reduce_sum(graph, tf.square(graph, clean_values,
    name .. "/clean_squared", "float32"), { 0 }, name .. "/clean_energy",
    "float32", false)
  local difference = tf.sub(graph, noisy_values, clean_values,
    name .. "/difference", "float32")
  local noise_energy = tf.maximum(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/noise_squared", "float32"), { 0 },
    name .. "/noise_energy", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_noise_energy", "float32")
  local ratio = tf.div(graph, clean_energy, noise_energy, name .. "/ratio",
    "float32")
  local logarithm = tf.div(graph, tf.log(graph, ratio, name .. "/log",
    "float32"), tf.constant(graph, math.log(10), name .. "/log_ten",
    "float32"), name .. "/log10", "float32")
  return tf.mul(graph, logarithm, tf.constant(graph, 10, name .. "/ten",
    "float32"), name, "float32")
end

Metrics.SignalToNoiseRatio = Metrics.signal_to_noise_ratio

function Metrics.peak_amplitude(graph, signal, options)
  options = options or {}
  local name = options.name or "peak_amplitude"
  local values = signal_values(graph, signal, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.PeakAmplitude = Metrics.peak_amplitude

function Metrics.average_magnitude(graph, signal, options)
  options = options or {}
  local name = options.name or "average_magnitude"
  local values = signal_values(graph, signal, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.AverageMagnitude = Metrics.average_magnitude

function Metrics.dynamic_range(graph, signal, options)
  options = options or {}
  local name = options.name or "dynamic_range"
  local values = signal_values(graph, signal, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.DynamicRange = Metrics.dynamic_range

function Metrics.rms_to_peak_ratio(graph, signal, options)
  options = options or {}
  local name = options.name or "rms_to_peak_ratio"
  local rms = Metrics.root_mean_square(graph, signal, { name = name .. "/rms" })
  local peak = Metrics.peak_amplitude(graph, signal,
    { name = name .. "/peak" })
  peak = tf.maximum(graph, peak, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_peak", "float32")
  return tf.div(graph, rms, peak, name, "float32")
end

Metrics.RMSToPeakRatio = Metrics.rms_to_peak_ratio

function Metrics.zero_crossing_rate(graph, signal, options)
  options = options or {}
  local name = options.name or "zero_crossing_rate"
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local values = signal_values(graph, signal, name)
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
  local previous_positive = tf.cast(graph, tf.greater(graph, previous,
    tf.constant(graph, 0, name .. "/zero_previous", "float32"),
    name .. "/previous_positive", "float32"), "bool", "float32",
    name .. "/previous_sign")
  local following_positive = tf.cast(graph, tf.greater(graph, following,
    tf.constant(graph, 0, name .. "/zero_following", "float32"),
    name .. "/following_positive", "float32"), "bool", "float32",
    name .. "/following_sign")
  local changes = tf.abs(graph, tf.sub(graph, following_positive,
    previous_positive, name .. "/sign_difference", "float32"),
    name .. "/changes", "float32")
  return tf.reduce_mean(graph, changes, { 0 }, name, "float32", false)
end

Metrics.ZeroCrossingRate = Metrics.zero_crossing_rate

function Metrics.signal_positive_ratio(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_positive_ratio"
  local values = signal_values(graph, signal, name)
  local positive = tf.cast(graph, tf.greater(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/positive", "float32"), "bool",
    "float32", name .. "/positive_float")
  return tf.reduce_mean(graph, positive, { 0 }, name, "float32", false)
end

Metrics.SignalPositiveRatio = Metrics.signal_positive_ratio

function Metrics.signal_negative_ratio(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_negative_ratio"
  local values = signal_values(graph, signal, name)
  local negative = tf.cast(graph, tf.less(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/negative", "float32"), "bool",
    "float32", name .. "/negative_float")
  return tf.reduce_mean(graph, negative, { 0 }, name, "float32", false)
end

Metrics.SignalNegativeRatio = Metrics.signal_negative_ratio

function Metrics.signal_zero_ratio(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_zero_ratio"
  local values = signal_values(graph, signal, name)
  local zero = tf.cast(graph, tf.equal(graph, values, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/zero_mask", "float32"), "bool",
    "float32", name .. "/zero_float")
  return tf.reduce_mean(graph, zero, { 0 }, name, "float32", false)
end

Metrics.SignalZeroRatio = Metrics.signal_zero_ratio

function Metrics.signal_gradient_energy(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_gradient_energy"
  local length = options.length
  if type(length) ~= "number" or length < 2 then
    error(name .. " requires options.length >= 2", 3)
  end
  local values = signal_values(graph, signal, name)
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

Metrics.SignalGradientEnergy = Metrics.signal_gradient_energy

function Metrics.signal_smoothness(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_smoothness"
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local values = signal_values(graph, signal, name)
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

Metrics.SignalSmoothness = Metrics.signal_smoothness

function Metrics.signal_mean_absolute_difference(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_mean_absolute_difference"
  local clean_values = signal_values(graph, clean, name .. "/clean")
  local noisy_values = signal_values(graph, noisy, name .. "/noisy")
  local difference = tf.abs(graph, tf.sub(graph, noisy_values, clean_values,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.SignalMeanAbsoluteDifference =
  Metrics.signal_mean_absolute_difference

function Metrics.signal_variance(graph, signal, options)
  options = options or {}
  local name = options.name or "signal_variance"
  local values = signal_values(graph, signal, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.SignalVariance = Metrics.signal_variance

local function signal_centered(graph, clean, noisy, name)
  local clean_values = signal_values(graph, clean, name .. "/clean")
  local noisy_values = signal_values(graph, noisy, name .. "/noisy")
  local clean_mean = tf.reduce_mean(graph, clean_values, { 0 },
    name .. "/clean_mean", "float32", false)
  local noisy_mean = tf.reduce_mean(graph, noisy_values, { 0 },
    name .. "/noisy_mean", "float32", false)
  local clean_centered = tf.sub(graph, clean_values, clean_mean,
    name .. "/clean_centered", "float32")
  local noisy_centered = tf.sub(graph, noisy_values, noisy_mean,
    name .. "/noisy_centered", "float32")
  return clean_centered, noisy_centered
end

function Metrics.signal_covariance(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_covariance"
  local clean_centered, noisy_centered = signal_centered(graph, clean, noisy,
    name)
  return tf.reduce_mean(graph, tf.mul(graph, clean_centered, noisy_centered,
    name .. "/product", "float32"), { 0 }, name, "float32", false)
end

Metrics.SignalCovariance = Metrics.signal_covariance

function Metrics.signal_correlation(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_correlation"
  local clean_centered, noisy_centered = signal_centered(graph, clean, noisy,
    name)
  local covariance = tf.reduce_mean(graph, tf.mul(graph, clean_centered,
    noisy_centered, name .. "/product", "float32"), { 0 },
    name .. "/covariance", "float32", false)
  local clean_variance = tf.reduce_mean(graph, tf.square(graph,
    clean_centered, name .. "/clean_squared", "float32"), { 0 },
    name .. "/clean_variance", "float32", false)
  local noisy_variance = tf.reduce_mean(graph, tf.square(graph,
    noisy_centered, name .. "/noisy_squared", "float32"), { 0 },
    name .. "/noisy_variance", "float32", false)
  local denominator = tf.add(graph, tf.sqrt(graph, tf.mul(graph,
    clean_variance, noisy_variance, name .. "/variance_product", "float32"),
    name .. "/denominator_root", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, covariance, denominator, name, "float32")
end

Metrics.SignalCorrelation = Metrics.signal_correlation

function Metrics.signal_cosine_similarity(graph, clean, noisy, options)
  options = options or {}
  local name = options.name or "signal_cosine_similarity"
  local clean_values = signal_values(graph, clean, name .. "/clean")
  local noisy_values = signal_values(graph, noisy, name .. "/noisy")
  local dot = tf.reduce_sum(graph, tf.mul(graph, clean_values, noisy_values,
    name .. "/dot_product", "float32"), { 0 }, name .. "/dot", "float32",
    false)
  local clean_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    clean_values, name .. "/clean_squared", "float32"), { 0 },
    name .. "/clean_sum", "float32", false), name .. "/clean_norm", "float32")
  local noisy_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    noisy_values, name .. "/noisy_squared", "float32"), { 0 },
    name .. "/noisy_sum", "float32", false), name .. "/noisy_norm", "float32")
  local denominator = tf.add(graph, tf.mul(graph, clean_norm, noisy_norm,
    name .. "/norm_product", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  return tf.div(graph, dot, denominator, name, "float32")
end

Metrics.SignalCosineSimilarity = Metrics.signal_cosine_similarity

local function histogram_values(graph, counts, bins, name)
  local counts_float = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    counts, counts.dtype or "float32", "float32", name .. "/counts_int"),
    name .. "/counts", "float32"), "float32", "float32",
    name .. "/counts_flat")
  local bin_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, bins,
    bins.dtype or "float32", "float32", name .. "/bins_int"),
    name .. "/bins", "float32"), "float32", "float32", name .. "/bins_flat")
  local total = tf.maximum(graph, tf.reduce_sum(graph, counts_float, { 0 },
    name .. "/total_raw", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/total", "float32")
  local probabilities = tf.div(graph, counts_float, total,
    name .. "/probabilities", "float32")
  local mean = tf.reduce_sum(graph, tf.mul(graph, probabilities, bin_values,
    name .. "/mean_product", "float32"), { 0 }, name .. "/mean_raw",
    "float32", false)
  local difference = tf.sub(graph, bin_values, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_sum(graph, tf.mul(graph, probabilities,
    tf.square(graph, difference, name .. "/squared", "float32"),
    name .. "/variance_product", "float32"), { 0 }, name .. "/variance",
    "float32", false)
  local variance_safe = tf.maximum(graph, variance, tf.constant(graph, 1e-12,
    name .. "/variance_epsilon", "float32"), name .. "/safe_variance",
    "float32")
  return probabilities, bin_values, mean, difference, variance, variance_safe
end

function Metrics.histogram_mean(graph, counts, bins, options)
  options = options or {}
  local name = options.name or "histogram_mean"
  local _, _, mean = histogram_values(graph, counts, bins, name)
  return mean
end

Metrics.HistogramMean = Metrics.histogram_mean

function Metrics.histogram_std(graph, counts, bins, options)
  options = options or {}
  local name = options.name or "histogram_std"
  local _, _, _, _, variance = histogram_values(graph, counts, bins, name)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.HistogramStd = Metrics.histogram_std

function Metrics.histogram_entropy(graph, counts, bins, options)
  options = options or {}
  local name = options.name or "histogram_entropy"
  local probabilities = histogram_values(graph, counts, bins, name)
  local log_probabilities = tf.log(graph, tf.maximum(graph, probabilities,
    tf.constant(graph, 1e-12, name .. "/entropy_epsilon", "float32"),
    name .. "/safe_probabilities", "float32"), name .. "/log", "float32")
  local products = tf.mul(graph, probabilities, log_probabilities,
    name .. "/products", "float32")
  return tf.mul(graph, tf.reduce_sum(graph, products, { 0 }, name .. "/sum",
    "float32", false), tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name, "float32")
end

Metrics.HistogramEntropy = Metrics.histogram_entropy

function Metrics.histogram_skewness(graph, counts, bins, options)
  options = options or {}
  local name = options.name or "histogram_skewness"
  local probabilities, _, _, difference, _, variance_safe = histogram_values(
    graph, counts, bins, name)
  local third = tf.mul(graph, probabilities, tf.pow(graph, difference,
    tf.constant(graph, 3, name .. "/three", "float32"), name .. "/cubed",
    "float32"), name .. "/third_product", "float32")
  local third_moment = tf.reduce_sum(graph, third, { 0 },
    name .. "/third_moment", "float32", false)
  local denominator = tf.pow(graph, variance_safe, tf.constant(graph, 1.5,
    name .. "/one_half", "float32"), name .. "/std_cubed", "float32")
  return tf.div(graph, third_moment, denominator, name, "float32")
end

Metrics.HistogramSkewness = Metrics.histogram_skewness

function Metrics.histogram_kurtosis(graph, counts, bins, options)
  options = options or {}
  local name = options.name or "histogram_kurtosis"
  local probabilities, _, _, difference, variance, _ = histogram_values(
    graph, counts, bins, name)
  local fourth = tf.mul(graph, probabilities, tf.pow(graph, difference,
    tf.constant(graph, 4, name .. "/four", "float32"), name .. "/fourth_power",
    "float32"), name .. "/fourth_product", "float32")
  local fourth_moment = tf.reduce_sum(graph, fourth, { 0 },
    name .. "/fourth_moment", "float32", false)
  local denominator = tf.maximum(graph, tf.square(graph, variance,
    name .. "/variance_squared", "float32"), tf.constant(graph, 1e-12,
    name .. "/denominator_epsilon", "float32"), name .. "/denominator",
    "float32")
  return tf.div(graph, fourth_moment, denominator, name, "float32")
end

Metrics.HistogramKurtosis = Metrics.histogram_kurtosis

local function histogram_probabilities(graph, counts, name)
  local values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, counts,
    counts.dtype or "float32", "float32", name .. "/counts_int"),
    name .. "/counts", "float32"), "float32", "float32",
    name .. "/counts_flat")
  local total = tf.maximum(graph, tf.reduce_sum(graph, values, { 0 },
    name .. "/total_raw", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/total", "float32")
  return tf.div(graph, values, total, name .. "/probabilities", "float32")
end

local function histogram_safe(graph, probabilities, name)
  return tf.maximum(graph, probabilities, tf.constant(graph, 1e-12,
    name .. "/safe_epsilon", "float32"), name .. "/safe", "float32")
end

function Metrics.histogram_l1_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_l1_distance"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local difference = tf.abs(graph, tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32"),
    name .. "/absolute", "float32")
  return tf.reduce_sum(graph, difference, { 0 }, name, "float32", false)
end

Metrics.HistogramL1Distance = Metrics.histogram_l1_distance

function Metrics.histogram_l2_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_l2_distance"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32")
  return tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.HistogramL2Distance = Metrics.histogram_l2_distance

function Metrics.histogram_cross_entropy(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_cross_entropy"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_safe(graph,
    histogram_probabilities(graph, prediction, name .. "/prediction"),
    name .. "/prediction")
  local products = tf.mul(graph, histogram_safe(graph, target_probabilities,
    name .. "/target"), tf.log(graph, prediction_probabilities,
    name .. "/log", "float32"), name .. "/products", "float32")
  return tf.mul(graph, tf.reduce_sum(graph, products, { 0 },
    name .. "/sum", "float32", false), tf.constant(graph, -1,
    name .. "/minus_one", "float32"), name, "float32")
end

Metrics.HistogramCrossEntropy = Metrics.histogram_cross_entropy

local function histogram_kl_values(graph, first, second, name)
  local first_safe = histogram_safe(graph, first, name .. "/first")
  local second_safe = histogram_safe(graph, second, name .. "/second")
  local log_ratio = tf.sub(graph, tf.log(graph, first_safe,
    name .. "/log_first", "float32"), tf.log(graph, second_safe,
    name .. "/log_second", "float32"), name .. "/log_ratio", "float32")
  return tf.reduce_sum(graph, tf.mul(graph, first_safe, log_ratio,
    name .. "/products", "float32"), { 0 }, name .. "/sum", "float32", false)
end

function Metrics.histogram_kl_divergence(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_kl_divergence"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  return histogram_kl_values(graph, target_probabilities,
    prediction_probabilities, name)
end

Metrics.HistogramKLDivergence = Metrics.histogram_kl_divergence

function Metrics.histogram_jensen_shannon_divergence(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_jensen_shannon_divergence"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local midpoint = tf.mul(graph, tf.add(graph, target_probabilities,
    prediction_probabilities, name .. "/probability_sum", "float32"),
    tf.constant(graph, 0.5, name .. "/half", "float32"), name .. "/midpoint",
    "float32")
  local first = histogram_kl_values(graph, target_probabilities, midpoint,
    name .. "/first")
  local second = histogram_kl_values(graph, prediction_probabilities,
    midpoint, name .. "/second")
  return tf.mul(graph, tf.add(graph, first, second, name .. "/sum",
    "float32"), tf.constant(graph, 0.5, name .. "/half_result", "float32"),
    name, "float32")
end

Metrics.HistogramJensenShannonDivergence =
  Metrics.histogram_jensen_shannon_divergence

function Metrics.histogram_chi_square_distance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_chi_square_distance"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local difference = tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32")
  local denominator = tf.add(graph, target_probabilities,
    prediction_probabilities, name .. "/denominator_raw", "float32")
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local values = tf.div(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), denominator, name .. "/values", "float32")
  return tf.reduce_sum(graph, values, { 0 }, name, "float32", false)
end

Metrics.HistogramChiSquareDistance = Metrics.histogram_chi_square_distance

function Metrics.histogram_bhattacharyya_distance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_bhattacharyya_distance"
  local target_probabilities = histogram_safe(graph,
    histogram_probabilities(graph, target, name .. "/target"),
    name .. "/target")
  local prediction_probabilities = histogram_safe(graph,
    histogram_probabilities(graph, prediction, name .. "/prediction"),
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

Metrics.HistogramBhattacharyyaDistance =
  Metrics.histogram_bhattacharyya_distance

function Metrics.histogram_hellinger_distance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_hellinger_distance"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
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

Metrics.HistogramHellingerDistance = Metrics.histogram_hellinger_distance

function Metrics.histogram_total_variation_distance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "histogram_total_variation_distance"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local absolute = tf.abs(graph, tf.sub(graph, target_probabilities,
    prediction_probabilities, name .. "/difference", "float32"),
    name .. "/absolute", "float32")
  local total = tf.reduce_sum(graph, absolute, { 0 }, name .. "/sum",
    "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.HistogramTotalVariationDistance =
  Metrics.histogram_total_variation_distance

function Metrics.histogram_overlap(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "histogram_overlap"
  local target_probabilities = histogram_probabilities(graph, target,
    name .. "/target")
  local prediction_probabilities = histogram_probabilities(graph, prediction,
    name .. "/prediction")
  local minimum = tf.minimum(graph, target_probabilities,
    prediction_probabilities, name .. "/minimum", "float32")
  return tf.reduce_sum(graph, minimum, { 0 }, name, "float32", false)
end

Metrics.HistogramOverlap = Metrics.histogram_overlap

local function point_metric_values(graph, target, prediction, name)
  target = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  prediction = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, prediction, target, name .. "/difference",
    "float32")
  local distances = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/squared", "float32"), { 1 },
    name .. "/squared_sum", "float32", false), name .. "/distances",
    "float32")
  return difference, distances
end

function Metrics.point_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_distance"
  local _, distances = point_metric_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, distances, { 0 }, name, "float32", false)
end

Metrics.PointDistance = Metrics.point_distance

function Metrics.point_accuracy(graph, target, prediction, threshold, options)
  options = options or {}
  local name = options.name or "point_accuracy"
  local _, distances = point_metric_values(graph, target, prediction, name)
  local correct = tf.cast(graph, tf.less_equal(graph, distances,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/within", "float32"), "bool", "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.PointAccuracy = Metrics.point_accuracy

function Metrics.point_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_mae"
  local difference = point_metric_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Metrics.PointMAE = Metrics.point_mae

function Metrics.point_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "point_rmse"
  local difference = point_metric_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/error_squared", "float32"), { 0, 1 }, name .. "/mean",
    "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.PointRMSE = Metrics.point_rmse

function Metrics.point_outlier_rate(graph, target, prediction, threshold,
    options)
  options = options or {}
  local name = options.name or "point_outlier_rate"
  local _, distances = point_metric_values(graph, target, prediction, name)
  local outlier = tf.cast(graph, tf.greater(graph, distances,
    tf.constant(graph, threshold, name .. "/threshold", "float32"),
    name .. "/outside", "float32"), "bool", "float32", name .. "/outlier")
  return tf.reduce_mean(graph, outlier, { 0 }, name, "float32", false)
end

Metrics.PointOutlierRate = Metrics.point_outlier_rate

local function embedding_pair_values(graph, target, prediction, name)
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
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  local difference = tf.sub(graph, prediction, target, name .. "/difference",
    "float32")
  local distance = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 1 },
    name .. "/difference_sum", "float32", false), name .. "/distance",
    "float32")
  return cosine, distance
end

function Metrics.embedding_cosine_similarity(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_cosine_similarity"
  local cosine = embedding_pair_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, cosine, { 0 }, name, "float32", false)
end

Metrics.EmbeddingCosineSimilarity = Metrics.embedding_cosine_similarity

function Metrics.embedding_cosine_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_cosine_distance"
  local cosine = embedding_pair_values(graph, target, prediction, name)
  local distance = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_distance", "float32"), cosine, name .. "/distances",
    "float32")
  return tf.reduce_mean(graph, distance, { 0 }, name, "float32", false)
end

Metrics.EmbeddingCosineDistance = Metrics.embedding_cosine_distance

function Metrics.embedding_l2_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_l2_distance"
  local _, distance = embedding_pair_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, distance, { 0 }, name, "float32", false)
end

Metrics.EmbeddingL2Distance = Metrics.embedding_l2_distance

function Metrics.embedding_centroid_distance(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_distance"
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

Metrics.EmbeddingCentroidDistance = Metrics.embedding_centroid_distance

function Metrics.embedding_pairwise_cosine_mean(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_mean"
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
  local cosine = tf.maximum(graph, tf.minimum(graph, gram, tf.constant(graph,
    1, name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
  return tf.reduce_mean(graph, cosine, { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseCosineMean = Metrics.embedding_pairwise_cosine_mean

local function embedding_pairwise_gram(graph, embeddings, name)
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

function Metrics.embedding_pairwise_cosine_std(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_std"
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, gram, { 0, 1 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, gram, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/std_squared", "float32"), { 0, 1 }, name .. "/variance",
    "float32", false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.EmbeddingPairwiseCosineStd = Metrics.embedding_pairwise_cosine_std

function Metrics.embedding_pairwise_cosine_max(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_max"
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  return tf.reduce_max(graph, gram, { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseCosineMax = Metrics.embedding_pairwise_cosine_max

function Metrics.embedding_pairwise_cosine_min(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_min"
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  return tf.reduce_min(graph, gram, { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseCosineMin = Metrics.embedding_pairwise_cosine_min

function Metrics.embedding_centroid_norm(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_norm"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, centroid,
    name .. "/centroid_squared", "float32"), { 0 }, name .. "/centroid_sum",
    "float32", false), name, "float32")
end

Metrics.EmbeddingCentroidNorm = Metrics.embedding_centroid_norm

function Metrics.embedding_variance(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_variance"
  local values = tf.cast(graph, embeddings, embeddings.dtype or "float32",
    "float32", name .. "/embeddings")
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/difference",
    "float32")
  local per_dimension = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/per_dimension",
    "float32", false)
  return tf.reduce_mean(graph, per_dimension, { 0 }, name, "float32", false)
end

Metrics.EmbeddingVariance = Metrics.embedding_variance

function Metrics.embedding_pairwise_cosine_variance(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_cosine_variance"
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, gram, { 0, 1 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, gram, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseCosineVariance =
  Metrics.embedding_pairwise_cosine_variance

local function embedding_centroid_cosines(graph, embeddings, name)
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
  local cosine = tf.reduce_sum(graph, tf.mul(graph, normalized,
    normalized_centroid, name .. "/product", "float32"), { 1 },
    name .. "/cosine", "float32", false)
  return tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

function Metrics.embedding_centroid_cosine_mean(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_mean"
  local cosine = embedding_centroid_cosines(graph, embeddings, name)
  return tf.reduce_mean(graph, cosine, { 0 }, name, "float32", false)
end

Metrics.EmbeddingCentroidCosineMean = Metrics.embedding_centroid_cosine_mean

function Metrics.embedding_centroid_cosine_min(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_min"
  local cosine = embedding_centroid_cosines(graph, embeddings, name)
  return tf.reduce_min(graph, cosine, { 0 }, name, "float32", false)
end

Metrics.EmbeddingCentroidCosineMin = Metrics.embedding_centroid_cosine_min

function Metrics.embedding_centroid_cosine_max(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_max"
  local cosine = embedding_centroid_cosines(graph, embeddings, name)
  return tf.reduce_max(graph, cosine, { 0 }, name, "float32", false)
end

Metrics.EmbeddingCentroidCosineMax = Metrics.embedding_centroid_cosine_max

function Metrics.embedding_centroid_cosine_std(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_centroid_cosine_std"
  local cosine = embedding_centroid_cosines(graph, embeddings, name)
  local mean = tf.reduce_mean(graph, cosine, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, cosine, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/std_squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.EmbeddingCentroidCosineStd = Metrics.embedding_centroid_cosine_std

local function embedding_metric_identity(graph, size, name)
  local values = {}
  for row = 1, size do
    values[row] = {}
    for column = 1, size do values[row][column] = row == column and 1 or 0 end
  end
  return tf.constant(graph, values, name, "float32")
end

function Metrics.embedding_alignment(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "embedding_alignment"
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  local difference = tf.sub(graph, predictions, targets, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingAlignment = Metrics.embedding_alignment

function Metrics.embedding_uniformity(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_uniformity"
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
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, kernel, mask,
    name .. "/masked_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_count", "float32")
  local mean = tf.div(graph, total, count, name .. "/mean", "float32")
  return tf.log(graph, tf.maximum(graph, mean, tf.constant(graph, 1e-12,
    name .. "/log_epsilon", "float32"), name .. "/safe_mean", "float32"), name,
    "float32")
end

Metrics.EmbeddingUniformity = Metrics.embedding_uniformity

local function embedding_label_masks(graph, labels, size, name)
  local values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, labels,
    labels.dtype or "int32", "int32", name .. "/labels_int"), name .. "/labels",
    "int32"), "int32", "int32", name .. "/labels_flat")
  local column = tf.expand_dims(graph, values, 1, name .. "/labels_column",
    "int32")
  local row = tf.expand_dims(graph, values, 0, name .. "/labels_row", "int32")
  local same = tf.cast(graph, tf.equal(graph, column, row,
    name .. "/same_labels", "int32"), "bool", "float32",
    name .. "/same_float")
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local off_diagonal = tf.sub(graph, tf.constant(graph, 1,
    name .. "/offdiagonal_one", "float32"), identity,
    name .. "/off_diagonal", "float32")
  local positive = tf.mul(graph, same, off_diagonal, name .. "/positive_mask",
    "float32")
  local negative = tf.sub(graph, tf.constant(graph, 1, name .. "/negative_one",
    "float32"), same, name .. "/negative_mask", "float32")
  return positive, negative
end

local function embedding_label_similarity(graph, embeddings, labels, positive,
    options, name)
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  local positive_mask, negative_mask = embedding_label_masks(graph, labels,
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

function Metrics.embedding_positive_similarity(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_positive_similarity"
  return embedding_label_similarity(graph, embeddings, labels, true, options,
    name)
end

Metrics.EmbeddingPositiveSimilarity = Metrics.embedding_positive_similarity

function Metrics.embedding_negative_similarity(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_negative_similarity"
  return embedding_label_similarity(graph, embeddings, labels, false, options,
    name)
end

Metrics.EmbeddingNegativeSimilarity = Metrics.embedding_negative_similarity

function Metrics.embedding_similarity_gap(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_similarity_gap"
  local positive = Metrics.embedding_positive_similarity(graph, embeddings,
    labels, { num_embeddings = options.num_embeddings,
      name = name .. "/positive" })
  local negative = Metrics.embedding_negative_similarity(graph, embeddings,
    labels, { num_embeddings = options.num_embeddings,
      name = name .. "/negative" })
  return tf.sub(graph, positive, negative, name, "float32")
end

Metrics.EmbeddingSimilarityGap = Metrics.embedding_similarity_gap

local function embedding_retrieval_data(graph, embeddings, labels, options, name)
  local size = options.num_embeddings
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.num_embeddings >= 2", 3)
  end
  local gram = embedding_pairwise_gram(graph, embeddings, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local masked = tf.sub(graph, gram, tf.mul(graph, identity, tf.constant(graph,
    1e9, name .. "/large", "float32"), name .. "/diagonal", "float32"),
    name .. "/masked_gram", "float32")
  local relevant = embedding_label_masks(graph, labels, size,
    name .. "/labels")
  local column = tf.expand_dims(graph, masked, 1, name .. "/column",
    "float32")
  local row = tf.expand_dims(graph, masked, 2, name .. "/row", "float32")
  local greater = tf.cast(graph, tf.greater(graph, column, row,
    name .. "/greater", "float32"), "bool", "float32", name .. "/greater_float")
  local rank = tf.reduce_sum(graph, greater, { 2 }, name .. "/rank", "float32",
    false)
  return relevant, rank
end

local function embedding_relevant_counts(graph, relevant, name)
  return tf.reduce_sum(graph, relevant, { 1 }, name .. "/relevant_counts",
    "float32", false)
end

function Metrics.embedding_retrieval_precision_at_k(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_precision_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = tf.cast(graph, tf.less(graph, rank, tf.constant(graph, k,
    name .. "/k", "float32"), name .. "/top", "float32"), "bool", "float32",
    name .. "/top_float")
  local hits = tf.reduce_sum(graph, tf.mul(graph, relevant, top,
    name .. "/hit_product", "float32"), { 1 }, name .. "/hits", "float32",
    false)
  local precision = tf.div(graph, hits, tf.constant(graph, k, name .. "/divisor",
    "float32"), name .. "/precision", "float32")
  return tf.reduce_mean(graph, precision, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalPrecisionAtK =
  Metrics.embedding_retrieval_precision_at_k

function Metrics.embedding_retrieval_recall_at_k(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_recall_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = tf.cast(graph, tf.less(graph, rank, tf.constant(graph, k,
    name .. "/k", "float32"), name .. "/top", "float32"), "bool", "float32",
    name .. "/top_float")
  local hits = tf.reduce_sum(graph, tf.mul(graph, relevant, top,
    name .. "/hit_product", "float32"), { 1 }, name .. "/hits", "float32",
    false)
  local counts = tf.maximum(graph, embedding_relevant_counts(graph, relevant,
    name), tf.constant(graph, 1e-12, name .. "/recall_epsilon", "float32"),
    name .. "/safe_counts", "float32")
  local recall = tf.div(graph, hits, counts, name .. "/recall", "float32")
  return tf.reduce_mean(graph, recall, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalRecallAtK =
  Metrics.embedding_retrieval_recall_at_k

function Metrics.embedding_retrieval_mrr(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_retrieval_mrr"
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local reciprocal = tf.div(graph, relevant, tf.add(graph, rank,
    tf.constant(graph, 1, name .. "/mrr_one", "float32"), name .. "/rank_offset",
    "float32"), name .. "/reciprocal", "float32")
  local best = tf.reduce_max(graph, reciprocal, { 1 },
    name .. "/best_reciprocal", "float32", false)
  return tf.reduce_mean(graph, best, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalMRR = Metrics.embedding_retrieval_mrr

function Metrics.embedding_retrieval_map(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_retrieval_map"
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local rank_column = tf.expand_dims(graph, rank, 1, name .. "/rank_column",
    "float32")
  local rank_row = tf.expand_dims(graph, rank, 2, name .. "/rank_row",
    "float32")
  local within = tf.cast(graph, tf.less_equal(graph, rank_column, rank_row,
    name .. "/within_rank", "float32"), "bool", "float32",
    name .. "/within_float")
  local relevant_column = tf.expand_dims(graph, relevant, 1,
    name .. "/relevant_column", "float32")
  local cumulative = tf.reduce_sum(graph, tf.mul(graph, relevant_column,
    within, name .. "/cumulative_product", "float32"), { 2 },
    name .. "/cumulative", "float32", false)
  local precision = tf.div(graph, cumulative, tf.add(graph, rank,
    tf.constant(graph, 1, name .. "/map_one", "float32"), name .. "/rank_offset",
    "float32"), name .. "/precision", "float32")
  local weighted = tf.mul(graph, relevant, precision, name .. "/weighted",
    "float32")
  local totals = tf.reduce_sum(graph, weighted, { 1 }, name .. "/totals",
    "float32", false)
  local counts = tf.maximum(graph, embedding_relevant_counts(graph, relevant,
    name), tf.constant(graph, 1e-12, name .. "/map_epsilon", "float32"),
    name .. "/safe_counts", "float32")
  local average_precision = tf.div(graph, totals, counts,
    name .. "/average_precision", "float32")
  return tf.reduce_mean(graph, average_precision, { 0 }, name, "float32",
    false)
end

Metrics.EmbeddingRetrievalMAP = Metrics.embedding_retrieval_map

function Metrics.embedding_retrieval_accuracy(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_retrieval_accuracy"
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local first = tf.cast(graph, tf.less(graph, rank, tf.constant(graph, 1,
    name .. "/accuracy_one", "float32"), name .. "/top_one", "float32"), "bool",
    "float32", name .. "/top_one_float")
  local hits = tf.reduce_sum(graph, tf.mul(graph, relevant, first,
    name .. "/hit_product", "float32"), { 1 }, name .. "/hits", "float32",
    false)
  local correct = tf.cast(graph, tf.greater(graph, hits, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/has_hit", "float32"), "bool",
    "float32", name .. "/correct")
  return tf.reduce_mean(graph, correct, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalAccuracy = Metrics.embedding_retrieval_accuracy

local function embedding_retrieval_top_mask(graph, rank, k, name)
  return tf.cast(graph, tf.less(graph, rank, tf.constant(graph, k,
    name .. "/k", "float32"), name .. "/top", "float32"), "bool", "float32",
    name .. "/top_float")
end

function Metrics.embedding_retrieval_hit_rate_at_k(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_hit_rate_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = embedding_retrieval_top_mask(graph, rank, k, name)
  local hits = tf.reduce_sum(graph, tf.mul(graph, relevant, top,
    name .. "/hit_product", "float32"), { 1 }, name .. "/hits", "float32",
    false)
  local has_hit = tf.cast(graph, tf.greater(graph, hits, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/any_hit", "float32"), "bool",
    "float32", name .. "/has_hit")
  return tf.reduce_mean(graph, has_hit, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalHitRateAtK =
  Metrics.embedding_retrieval_hit_rate_at_k

function Metrics.embedding_retrieval_f1_at_k(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_retrieval_f1_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = embedding_retrieval_top_mask(graph, rank, k, name)
  local hits = tf.reduce_sum(graph, tf.mul(graph, relevant, top,
    name .. "/hit_product", "float32"), { 1 }, name .. "/hits", "float32",
    false)
  local precision = tf.div(graph, hits, tf.constant(graph, k,
    name .. "/precision_divisor", "float32"), name .. "/precision", "float32")
  local counts = tf.maximum(graph, embedding_relevant_counts(graph, relevant,
    name), tf.constant(graph, 1e-12, name .. "/f1_epsilon", "float32"),
    name .. "/safe_counts", "float32")
  local recall = tf.div(graph, hits, counts, name .. "/recall", "float32")
  local numerator = tf.mul(graph, tf.constant(graph, 2, name .. "/two",
    "float32"), tf.mul(graph, precision, recall, name .. "/product", "float32"),
    name .. "/numerator", "float32")
  local denominator = tf.add(graph, tf.add(graph, precision, recall,
    name .. "/sum", "float32"), tf.constant(graph, 1e-12,
    name .. "/denominator_epsilon", "float32"), name .. "/denominator",
    "float32")
  local f1 = tf.div(graph, numerator, denominator, name .. "/f1", "float32")
  return tf.reduce_mean(graph, f1, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalF1AtK = Metrics.embedding_retrieval_f1_at_k

function Metrics.embedding_retrieval_mrr_at_k(graph, embeddings, labels, options)
  options = options or {}
  local name = options.name or "embedding_retrieval_mrr_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = embedding_retrieval_top_mask(graph, rank, k, name)
  local reciprocal = tf.div(graph, tf.mul(graph, relevant, top,
    name .. "/relevant_top", "float32"), tf.add(graph, rank, tf.constant(graph,
    1, name .. "/mrr_one", "float32"), name .. "/rank_offset", "float32"),
    name .. "/reciprocal", "float32")
  local best = tf.reduce_max(graph, reciprocal, { 1 },
    name .. "/best_reciprocal", "float32", false)
  return tf.reduce_mean(graph, best, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalMRRAtK =
  Metrics.embedding_retrieval_mrr_at_k

function Metrics.embedding_retrieval_ndcg_at_k(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_ndcg_at_k"
  local k = options.k or 1
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local top = embedding_retrieval_top_mask(graph, rank, k, name)
  local log_denominator = tf.div(graph, tf.log(graph, tf.add(graph, rank,
    tf.constant(graph, 2, name .. "/two", "float32"), name .. "/rank_offset",
    "float32"), name .. "/log", "float32"), tf.constant(graph, math.log(2),
    name .. "/log_two", "float32"), name .. "/log2", "float32")
  local discounts = tf.div(graph, tf.constant(graph, 1, name .. "/ndcg_one",
    "float32"), log_denominator, name .. "/discounts", "float32")
  local dcg_terms = tf.mul(graph, tf.mul(graph, relevant, top,
    name .. "/relevant_top", "float32"), discounts, name .. "/dcg_terms",
    "float32")
  local dcg = tf.reduce_sum(graph, dcg_terms, { 1 }, name .. "/dcg",
    "float32", false)
  local counts = embedding_relevant_counts(graph, relevant, name)
  local count_column = tf.expand_dims(graph, counts, 1, name .. "/counts_column",
    "float32")
  local ideal_mask = tf.cast(graph, tf.less(graph, rank, count_column,
    name .. "/ideal_mask_raw", "float32"), "bool", "float32",
    name .. "/ideal_mask")
  local idcg_terms = tf.mul(graph, ideal_mask, discounts, name .. "/idcg_terms",
    "float32")
  local idcg = tf.reduce_sum(graph, idcg_terms, { 1 }, name .. "/idcg",
    "float32", false)
  idcg = tf.maximum(graph, idcg, tf.constant(graph, 1e-12,
    name .. "/idcg_epsilon", "float32"), name .. "/safe_idcg", "float32")
  local ndcg = tf.div(graph, dcg, idcg, name .. "/ndcg", "float32")
  return tf.reduce_mean(graph, ndcg, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalNDCGAtK =
  Metrics.embedding_retrieval_ndcg_at_k

function Metrics.embedding_retrieval_mean_rank(graph, embeddings, labels,
    options)
  options = options or {}
  local name = options.name or "embedding_retrieval_mean_rank"
  local relevant, rank = embedding_retrieval_data(graph, embeddings, labels,
    options, name)
  local is_relevant = tf.greater(graph, relevant, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/is_relevant", "float32")
  local masked_rank = tf.where(graph, is_relevant, rank, tf.constant(graph,
    1e9, name .. "/large_rank", "float32"), name .. "/masked_rank", "float32")
  local first_rank = tf.reduce_min(graph, masked_rank, { 1 },
    name .. "/first_rank", "float32", false)
  return tf.reduce_mean(graph, first_rank, { 0 }, name, "float32", false)
end

Metrics.EmbeddingRetrievalMeanRank = Metrics.embedding_retrieval_mean_rank

local function embedding_pairwise_distances(graph, embeddings, options, name)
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
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  return distances, mask
end

function Metrics.embedding_pairwise_distance_mean(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_mean"
  local distances, mask = embedding_pairwise_distances(graph, embeddings,
    options, name)
  local total = tf.reduce_sum(graph, tf.mul(graph, distances, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/total", "float32",
    false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/mean_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Metrics.EmbeddingPairwiseDistanceMean =
  Metrics.embedding_pairwise_distance_mean

function Metrics.embedding_pairwise_distance_variance(graph, embeddings,
    options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_variance"
  local distances, mask = embedding_pairwise_distances(graph, embeddings,
    options, name)
  local mean = Metrics.embedding_pairwise_distance_mean(graph, embeddings,
    { num_embeddings = options.num_embeddings, name = name .. "/mean" })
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

Metrics.EmbeddingPairwiseDistanceVariance =
  Metrics.embedding_pairwise_distance_variance

function Metrics.embedding_pairwise_distance_std(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_std"
  local variance = Metrics.embedding_pairwise_distance_variance(graph,
    embeddings, { num_embeddings = options.num_embeddings,
      name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.EmbeddingPairwiseDistanceStd = Metrics.embedding_pairwise_distance_std

function Metrics.embedding_pairwise_distance_max(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_max"
  local distances, mask = embedding_pairwise_distances(graph, embeddings,
    options, name)
  local masked = tf.where(graph, tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32"), distances,
    tf.constant(graph, -1e9, name .. "/large_negative", "float32"),
    name .. "/masked", "float32")
  return tf.reduce_max(graph, masked, { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseDistanceMax = Metrics.embedding_pairwise_distance_max

function Metrics.embedding_pairwise_distance_min(graph, embeddings, options)
  options = options or {}
  local name = options.name or "embedding_pairwise_distance_min"
  local distances, mask = embedding_pairwise_distances(graph, embeddings,
    options, name)
  local masked = tf.where(graph, tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32"), distances,
    tf.constant(graph, 1e9, name .. "/large_positive", "float32"),
    name .. "/masked", "float32")
  return tf.reduce_min(graph, masked, { 0, 1 }, name, "float32", false)
end

Metrics.EmbeddingPairwiseDistanceMin = Metrics.embedding_pairwise_distance_min

local function curve_values(graph, x, y, options, name)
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
    name .. "/x_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_values, next_index, 0, name .. "/x_next",
    "float32", "int32")
  local y_previous = tf.gather(graph, y_values, previous_index, 0,
    name .. "/y_previous", "float32", "int32")
  local y_next = tf.gather(graph, y_values, next_index, 0, name .. "/y_next",
    "float32", "int32")
  local x_difference = tf.sub(graph, x_next, x_previous, name .. "/x_difference",
    "float32")
  local y_difference = tf.sub(graph, y_next, y_previous, name .. "/y_difference",
    "float32")
  return x_difference, y_difference, y_previous, y_next
end

function Metrics.curve_length(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_length"
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local length = tf.sqrt(graph, tf.add(graph, tf.square(graph, x_difference,
    name .. "/x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32"),
    name .. "/segments", "float32")
  return tf.reduce_sum(graph, length, { 0 }, name, "float32", false)
end

Metrics.CurveLength = Metrics.curve_length

function Metrics.curve_auc(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_auc"
  local x_difference, _, y_previous, y_next = curve_values(graph, x, y,
    options, name)
  local heights = tf.mul(graph, tf.constant(graph, 0.5, name .. "/half",
    "float32"), tf.add(graph, y_previous, y_next, name .. "/height_sum",
    "float32"), name .. "/heights", "float32")
  local areas = tf.mul(graph, x_difference, heights, name .. "/areas",
    "float32")
  return tf.reduce_sum(graph, areas, { 0 }, name, "float32", false)
end

Metrics.CurveAUC = Metrics.curve_auc

local function curve_slopes(graph, x_difference, y_difference, name)
  local safe_x = tf.where(graph, tf.greater(graph, tf.abs(graph, x_difference,
    name .. "/x_absolute", "float32"), tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/nonzero", "float32"), x_difference,
    tf.constant(graph, 1e-12, name .. "/epsilon", "float32"),
    name .. "/safe_x", "float32")
  return tf.div(graph, y_difference, safe_x, name .. "/slopes", "float32")
end

function Metrics.curve_gradient_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_gradient_mean"
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local slopes = curve_slopes(graph, x_difference, y_difference, name)
  return tf.reduce_mean(graph, slopes, { 0 }, name, "float32", false)
end

Metrics.CurveGradientMean = Metrics.curve_gradient_mean

function Metrics.curve_gradient_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_gradient_std"
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local slopes = curve_slopes(graph, x_difference, y_difference, name)
  local mean = tf.reduce_mean(graph, slopes, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, slopes, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveGradientStd = Metrics.curve_gradient_std

function Metrics.curve_monotonicity(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_monotonicity"
  local _, y_difference = curve_values(graph, x, y, options, name)
  local nondecreasing = tf.cast(graph, tf.greater_equal(graph, y_difference,
    tf.constant(graph, 0, name .. "/zero", "float32"),
    name .. "/nondecreasing", "float32"), "bool", "float32",
    name .. "/nondecreasing_float")
  return tf.reduce_mean(graph, nondecreasing, { 0 }, name, "float32", false)
end

Metrics.CurveMonotonicity = Metrics.curve_monotonicity

local function curve_slope_values(graph, x, y, options, name)
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  return curve_slopes(graph, x_difference, y_difference, name)
end

function Metrics.curve_slope_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_max"
  local slopes = curve_slope_values(graph, x, y, options, name)
  return tf.reduce_max(graph, slopes, { 0 }, name, "float32", false)
end

Metrics.CurveSlopeMax = Metrics.curve_slope_max

function Metrics.curve_slope_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_min"
  local slopes = curve_slope_values(graph, x, y, options, name)
  return tf.reduce_min(graph, slopes, { 0 }, name, "float32", false)
end

Metrics.CurveSlopeMin = Metrics.curve_slope_min

function Metrics.curve_slope_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_variance"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, slopes, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, slopes, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSlopeVariance = Metrics.curve_slope_variance

local function curve_curvature_values(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local slopes = curve_slope_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous = tf.gather(graph, slopes, tf.constant(graph,
    previous_indices, name .. "/curvature_previous_indices", "int32"), 0,
    name .. "/curvature_previous", "float32", "int32")
  local following = tf.gather(graph, slopes, tf.constant(graph, next_indices,
    name .. "/curvature_next_indices", "int32"), 0,
    name .. "/curvature_following", "float32", "int32")
  return tf.abs(graph, tf.sub(graph, following, previous,
    name .. "/difference", "float32"), name .. "/curvature", "float32")
end

function Metrics.curve_curvature_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_mean"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, curvature, { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureMean = Metrics.curve_curvature_mean

function Metrics.curve_curvature_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_max"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  return tf.reduce_max(graph, curvature, { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureMax = Metrics.curve_curvature_max

function Metrics.curve_curvature_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_std"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, curvature, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, curvature, mean,
    name .. "/std_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveCurvatureStd = Metrics.curve_curvature_std

function Metrics.curve_chord_length(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_chord_length"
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
  local first_index = tf.constant(graph, { 0 }, name .. "/first_index",
    "int32")
  local last_index = tf.constant(graph, { length - 1 }, name .. "/last_index",
    "int32")
  local x_first = tf.gather(graph, x_values, first_index, 0,
    name .. "/x_first", "float32", "int32")
  local x_last = tf.gather(graph, x_values, last_index, 0, name .. "/x_last",
    "float32", "int32")
  local y_first = tf.gather(graph, y_values, first_index, 0,
    name .. "/y_first", "float32", "int32")
  local y_last = tf.gather(graph, y_values, last_index, 0, name .. "/y_last",
    "float32", "int32")
  local x_difference = tf.sub(graph, x_last, x_first, name .. "/x_difference",
    "float32")
  local y_difference = tf.sub(graph, y_last, y_first, name .. "/y_difference",
    "float32")
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.reduce_sum(graph, tf.sqrt(graph, squared, name .. "/chord",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveChordLength = Metrics.curve_chord_length

function Metrics.curve_straightness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_straightness"
  local chord = Metrics.curve_chord_length(graph, x, y,
    { length = options.length, name = name .. "/chord" })
  local length = Metrics.curve_length(graph, x, y,
    { length = options.length, name = name .. "/length" })
  length = tf.maximum(graph, length, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_length", "float32")
  return tf.div(graph, chord, length, name, "float32")
end

Metrics.CurveStraightness = Metrics.curve_straightness

function Metrics.curve_vertical_range(graph, _x, y, options)
  options = options or {}
  local name = options.name or "curve_vertical_range"
  local y_values = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y,
    y.dtype or "float32", "float32", name .. "/y_int"), name .. "/y",
    "float32"), "float32", "float32", name .. "/y_flat")
  local maximum = tf.reduce_max(graph, y_values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, y_values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveVerticalRange = Metrics.curve_vertical_range

function Metrics.curve_absolute_slope_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_absolute_slope_max"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local absolute = tf.abs(graph, slopes, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveAbsoluteSlopeMax = Metrics.curve_absolute_slope_max

local function vector_values(graph, vector, name)
  return tf.cast(graph, Ops.flatten(graph, tf.cast(graph, vector,
    vector.dtype or "float32", "float32", name .. "/vector_int"),
    name .. "/vector", "float32"), "float32", "float32",
    name .. "/vector_flat")
end

function Metrics.vector_l1_norm(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_l1_norm"
  local values = vector_values(graph, vector, name)
  return tf.reduce_sum(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.VectorL1Norm = Metrics.vector_l1_norm

function Metrics.vector_l2_norm(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_l2_norm"
  local values = vector_values(graph, vector, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_sum", "float32",
    false), name, "float32")
end

Metrics.VectorL2Norm = Metrics.vector_l2_norm

function Metrics.vector_linf_norm(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_linf_norm"
  local values = vector_values(graph, vector, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.VectorLinfNorm = Metrics.vector_linf_norm

local function vector_cosine_value(graph, target, prediction, name)
  local targets = vector_values(graph, target, name .. "/target")
  local predictions = vector_values(graph, prediction, name .. "/prediction")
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
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  return tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

function Metrics.vector_cosine_similarity(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_cosine_similarity"
  return vector_cosine_value(graph, target, prediction, name)
end

Metrics.VectorCosineSimilarity = Metrics.vector_cosine_similarity

function Metrics.vector_cosine_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_cosine_distance"
  local cosine = vector_cosine_value(graph, target, prediction, name .. "/cosine")
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    cosine, name, "float32")
end

Metrics.VectorCosineDistance = Metrics.vector_cosine_distance

local function vector_acos(graph, input, name)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", "float32")
  return desc:finish()
end

function Metrics.vector_angle(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_angle"
  local cosine = vector_cosine_value(graph, target, prediction, name)
  return vector_acos(graph, cosine, name .. "/angle")
end

Metrics.VectorAngle = Metrics.vector_angle

local function vector_difference_values(graph, target, prediction, name)
  local targets = vector_values(graph, target, name .. "/target")
  local predictions = vector_values(graph, prediction, name .. "/prediction")
  return tf.sub(graph, predictions, targets, name .. "/difference", "float32"),
    targets
end

function Metrics.vector_l1_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_l1_distance"
  local difference = vector_difference_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_sum(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.VectorL1Distance = Metrics.vector_l1_distance

function Metrics.vector_l2_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_l2_distance"
  local difference = vector_difference_values(graph, target, prediction, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_sum", "float32",
    false), name, "float32")
end

Metrics.VectorL2Distance = Metrics.vector_l2_distance

function Metrics.vector_linf_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_linf_distance"
  local difference = vector_difference_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.VectorLinfDistance = Metrics.vector_linf_distance

function Metrics.vector_relative_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_relative_error"
  local difference, targets = vector_difference_values(graph, target,
    prediction, name .. "/difference")
  local difference_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 0 },
    name .. "/difference_sum", "float32", false), name .. "/difference_norm",
    "float32")
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  target_norm = tf.maximum(graph, target_norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_target_norm", "float32")
  return tf.div(graph, difference_norm, target_norm, name, "float32")
end

Metrics.VectorRelativeError = Metrics.vector_relative_error

local function matrix_values(graph, matrix, name)
  return tf.cast(graph, matrix, matrix.dtype or "float32", "float32",
    name .. "/matrix")
end

function Metrics.matrix_frobenius_norm(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_frobenius_norm"
  local values = matrix_values(graph, matrix, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/squared_sum",
    "float32", false), name, "float32")
end

Metrics.MatrixFrobeniusNorm = Metrics.matrix_frobenius_norm

function Metrics.matrix_entrywise_mean(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_entrywise_mean"
  local values = matrix_values(graph, matrix, name)
  return tf.reduce_mean(graph, values, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixEntrywiseMean = Metrics.matrix_entrywise_mean

function Metrics.matrix_entrywise_std(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_entrywise_std"
  local values = matrix_values(graph, matrix, name)
  local mean = tf.reduce_mean(graph, values, { 0, 1 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.MatrixEntrywiseStd = Metrics.matrix_entrywise_std

function Metrics.matrix_max_abs(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_max_abs"
  local values = matrix_values(graph, matrix, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixMaxAbs = Metrics.matrix_max_abs

function Metrics.matrix_trace(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_trace"
  local size = options.size
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires a positive options.size", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  return tf.reduce_sum(graph, tf.mul(graph, values, identity,
    name .. "/diagonal_product", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixTrace = Metrics.matrix_trace

local function matrix_pair_values(graph, target, prediction, name)
  local targets = tf.cast(graph, target, target.dtype or "float32", "float32",
    name .. "/target")
  local predictions = tf.cast(graph, prediction, prediction.dtype or "float32",
    "float32", name .. "/prediction")
  return targets, predictions, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
end

function Metrics.matrix_l1_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_l1_distance"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_sum(graph, absolute, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixL1Distance = Metrics.matrix_l1_distance

function Metrics.matrix_l2_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_l2_distance"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  return tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/l2_squared", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixL2Distance = Metrics.matrix_l2_distance

function Metrics.matrix_frobenius_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_frobenius_distance"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/difference_squared", "float32"), { 0, 1 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Metrics.MatrixFrobeniusDistance = Metrics.matrix_frobenius_distance

function Metrics.matrix_relative_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_relative_error"
  local targets, _, difference = matrix_pair_values(graph, target, prediction,
    name)
  local difference_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 0, 1 },
    name .. "/difference_sum", "float32", false), name .. "/difference_norm",
    "float32")
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0, 1 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  target_norm = tf.maximum(graph, target_norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_target_norm", "float32")
  return tf.div(graph, difference_norm, target_norm, name, "float32")
end

Metrics.MatrixRelativeError = Metrics.matrix_relative_error

function Metrics.matrix_cosine_similarity(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_cosine_similarity"
  local targets, predictions = matrix_pair_values(graph, target, prediction,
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
    1e-12, name .. "/cosine_epsilon", "float32"), name .. "/denominator",
    "float32")
  local matrix_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  return tf.maximum(graph, tf.minimum(graph, matrix_cosine, tf.constant(graph,
    1, name .. "/cosine_max", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

Metrics.MatrixCosineSimilarity = Metrics.matrix_cosine_similarity

function Metrics.matrix_diagonal_mean(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_mean"
  local size = options.size
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires a positive options.size", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local diagonal_sum = tf.reduce_sum(graph, tf.mul(graph, values, identity,
    name .. "/diagonal_product", "float32"), { 0, 1 }, name .. "/diagonal_sum",
    "float32", false)
  return tf.div(graph, diagonal_sum, tf.constant(graph, size, name .. "/size",
    "float32"), name, "float32")
end

Metrics.MatrixDiagonalMean = Metrics.matrix_diagonal_mean

function Metrics.matrix_off_diagonal_mean(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_mean"
  local size = options.size
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.size >= 2", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, values, mask,
    name .. "/masked_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  return tf.div(graph, total, tf.constant(graph, size * size - size,
    name .. "/count", "float32"), name, "float32")
end

Metrics.MatrixOffDiagonalMean = Metrics.matrix_off_diagonal_mean

function Metrics.matrix_symmetry_error(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_symmetry_error"
  local values = matrix_values(graph, matrix, name)
  local transposed = tf.transpose(graph, values, { 1, 0 },
    name .. "/transposed", "float32")
  local difference = tf.sub(graph, values, transposed, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixSymmetryError = Metrics.matrix_symmetry_error

function Metrics.matrix_positive_ratio(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_positive_ratio"
  local values = matrix_values(graph, matrix, name)
  local positive = tf.cast(graph, tf.greater(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/positive", "float32"), "bool",
    "float32", name .. "/positive_float")
  return tf.reduce_mean(graph, positive, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixPositiveRatio = Metrics.matrix_positive_ratio

function Metrics.matrix_negative_ratio(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_negative_ratio"
  local values = matrix_values(graph, matrix, name)
  local negative = tf.cast(graph, tf.less(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/negative", "float32"), "bool",
    "float32", name .. "/negative_float")
  return tf.reduce_mean(graph, negative, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixNegativeRatio = Metrics.matrix_negative_ratio

local function matrix_diagonal_values(graph, matrix, options, name)
  local size = options.size
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires a positive options.size", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local flat = Ops.flatten(graph, values, name .. "/flat", "float32")
  local indices = {}
  for index = 0, size - 1 do
    indices[#indices + 1] = index * (size + 1)
  end
  return tf.gather(graph, flat, tf.constant(graph, indices,
    name .. "/diagonal_indices", "int32"), 0, name .. "/diagonal", "float32",
    "int32")
end

function Metrics.matrix_diagonal_std(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_std"
  local diagonal = matrix_diagonal_values(graph, matrix, options, name)
  local mean = tf.reduce_mean(graph, diagonal, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, diagonal, mean, name .. "/difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/variance", "float32",
    false)
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.MatrixDiagonalStd = Metrics.matrix_diagonal_std

function Metrics.matrix_diagonal_max(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_max"
  local diagonal = matrix_diagonal_values(graph, matrix, options, name)
  return tf.reduce_max(graph, diagonal, { 0 }, name, "float32", false)
end

Metrics.MatrixDiagonalMax = Metrics.matrix_diagonal_max

function Metrics.matrix_diagonal_min(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_min"
  local diagonal = matrix_diagonal_values(graph, matrix, options, name)
  return tf.reduce_min(graph, diagonal, { 0 }, name, "float32", false)
end

Metrics.MatrixDiagonalMin = Metrics.matrix_diagonal_min

function Metrics.matrix_off_diagonal_std(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_std"
  local size = options.size
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.size >= 2", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local count = tf.constant(graph, size * size - size, name .. "/count",
    "float32")
  local total = tf.reduce_sum(graph, tf.mul(graph, values, mask,
    name .. "/mean_product", "float32"), { 0, 1 }, name .. "/total",
    "float32", false)
  local mean = tf.div(graph, total, count, name .. "/mean", "float32")
  local squared_total = tf.reduce_sum(graph, tf.mul(graph, tf.square(graph,
    values, name .. "/squared", "float32"), mask, name .. "/squared_product",
    "float32"), { 0, 1 }, name .. "/squared_total", "float32", false)
  local squared_mean = tf.div(graph, squared_total, count,
    name .. "/squared_mean", "float32")
  local variance = tf.sub(graph, squared_mean, tf.square(graph, mean,
    name .. "/mean_squared", "float32"), name .. "/variance", "float32")
  variance = tf.maximum(graph, variance, tf.constant(graph, 1e-12,
    name .. "/variance_epsilon", "float32"), name .. "/safe_variance",
    "float32")
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.MatrixOffDiagonalStd = Metrics.matrix_off_diagonal_std

function Metrics.matrix_absolute_mean(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_absolute_mean"
  local values = matrix_values(graph, matrix, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixAbsoluteMean = Metrics.matrix_absolute_mean

function Metrics.matrix_diagonal_variance(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_variance"
  local diagonal = matrix_diagonal_values(graph, matrix, options, name)
  local mean = tf.reduce_mean(graph, diagonal, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, diagonal, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.MatrixDiagonalVariance = Metrics.matrix_diagonal_variance

function Metrics.matrix_diagonal_range(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_diagonal_range"
  local diagonal = matrix_diagonal_values(graph, matrix, options, name)
  local maximum = tf.reduce_max(graph, diagonal, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, diagonal, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.MatrixDiagonalRange = Metrics.matrix_diagonal_range

local function matrix_off_diagonal_extreme(graph, matrix, options, name, maximum)
  local size = options.size
  if type(size) ~= "number" or size < 2 then
    error(name .. " requires options.size >= 2", 3)
  end
  local values = matrix_values(graph, matrix, name)
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  if maximum then
    local masked = tf.where(graph, condition, values, tf.constant(graph, -1e9,
      name .. "/large_negative", "float32"), name .. "/masked", "float32")
    return tf.reduce_max(graph, masked, { 0, 1 }, name, "float32", false)
  end
  local masked = tf.where(graph, condition, values, tf.constant(graph, 1e9,
    name .. "/large_positive", "float32"), name .. "/masked", "float32")
  return tf.reduce_min(graph, masked, { 0, 1 }, name, "float32", false)
end

function Metrics.matrix_off_diagonal_max(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_max"
  return matrix_off_diagonal_extreme(graph, matrix, options, name, true)
end

Metrics.MatrixOffDiagonalMax = Metrics.matrix_off_diagonal_max

function Metrics.matrix_off_diagonal_min(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_min"
  return matrix_off_diagonal_extreme(graph, matrix, options, name, false)
end

Metrics.MatrixOffDiagonalMin = Metrics.matrix_off_diagonal_min

function Metrics.matrix_off_diagonal_range(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_off_diagonal_range"
  local maximum = Metrics.matrix_off_diagonal_max(graph, matrix,
    { size = options.size, name = name .. "/maximum" })
  local minimum = Metrics.matrix_off_diagonal_min(graph, matrix,
    { size = options.size, name = name .. "/minimum" })
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.MatrixOffDiagonalRange = Metrics.matrix_off_diagonal_range

local function tensor_metric_values(graph, tensor, name)
  return tf.cast(graph, Ops.flatten(graph, tf.cast(graph, tensor,
    tensor.dtype or "float32", "float32", name .. "/tensor_int"),
    name .. "/tensor", "float32"), "float32", "float32",
    name .. "/tensor_flat")
end

function Metrics.tensor_mean(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_mean"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.TensorMean = Metrics.tensor_mean

function Metrics.tensor_variance(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_variance"
  local values = tensor_metric_values(graph, tensor, name)
  local mean = tf.reduce_mean(graph, values, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, values, mean, name .. "/difference",
    "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorVariance = Metrics.tensor_variance

function Metrics.tensor_std(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_std"
  local variance = Metrics.tensor_variance(graph, tensor,
    { name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.TensorStd = Metrics.tensor_std

function Metrics.tensor_l1_norm(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_l1_norm"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_sum(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorL1Norm = Metrics.tensor_l1_norm

function Metrics.tensor_l2_norm(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_l2_norm"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, values,
    name .. "/squared", "float32"), { 0 }, name .. "/squared_sum", "float32",
    false), name, "float32")
end

Metrics.TensorL2Norm = Metrics.tensor_l2_norm

local function tensor_pair_values(graph, target, prediction, name)
  local targets = tensor_metric_values(graph, target, name .. "/target")
  local predictions = tensor_metric_values(graph, prediction,
    name .. "/prediction")
  return targets, predictions, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
end

function Metrics.tensor_l1_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_l1_distance"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_sum(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.TensorL1Distance = Metrics.tensor_l1_distance

function Metrics.tensor_l2_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_l2_distance"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  return tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/l2_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorL2Distance = Metrics.tensor_l2_distance

function Metrics.tensor_frobenius_distance(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_frobenius_distance"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, difference,
    name .. "/difference_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Metrics.TensorFrobeniusDistance = Metrics.tensor_frobenius_distance

function Metrics.tensor_relative_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_relative_error"
  local targets, _, difference = tensor_pair_values(graph, target, prediction,
    name)
  local difference_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    difference, name .. "/difference_squared", "float32"), { 0 },
    name .. "/difference_sum", "float32", false), name .. "/difference_norm",
    "float32")
  local target_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    targets, name .. "/target_squared", "float32"), { 0 },
    name .. "/target_sum", "float32", false), name .. "/target_norm",
    "float32")
  target_norm = tf.maximum(graph, target_norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_target_norm", "float32")
  return tf.div(graph, difference_norm, target_norm, name, "float32")
end

Metrics.TensorRelativeError = Metrics.tensor_relative_error

function Metrics.tensor_cosine_similarity(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_cosine_similarity"
  local targets, predictions = tensor_pair_values(graph, target, prediction,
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
    1e-12, name .. "/cosine_epsilon", "float32"), name .. "/denominator",
    "float32")
  local tensor_cosine = tf.div(graph, dot, denominator, name .. "/cosine",
    "float32")
  return tf.maximum(graph, tf.minimum(graph, tensor_cosine, tf.constant(graph,
    1, name .. "/cosine_max", "float32"), name .. "/cosine_min", "float32"),
    tf.constant(graph, -1, name .. "/minus_one", "float32"),
    name .. "/cosine_clamped", "float32")
end

Metrics.TensorCosineSimilarity = Metrics.tensor_cosine_similarity

function Metrics.tensor_max(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_max"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.TensorMax = Metrics.tensor_max

function Metrics.tensor_min(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_min"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.TensorMin = Metrics.tensor_min

function Metrics.tensor_range(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_range"
  local maximum = Metrics.tensor_max(graph, tensor,
    { name = name .. "/maximum" })
  local minimum = Metrics.tensor_min(graph, tensor,
    { name = name .. "/minimum" })
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.TensorRange = Metrics.tensor_range

function Metrics.tensor_absolute_mean(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_absolute_mean"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorAbsoluteMean = Metrics.tensor_absolute_mean

function Metrics.tensor_positive_ratio(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_positive_ratio"
  local values = tensor_metric_values(graph, tensor, name)
  local positive = tf.cast(graph, tf.greater(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/positive", "float32"), "bool",
    "float32", name .. "/positive_float")
  return tf.reduce_mean(graph, positive, { 0 }, name, "float32", false)
end

Metrics.TensorPositiveRatio = Metrics.tensor_positive_ratio

local function tensor_count(graph, values, comparison, name)
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local mask = comparison(graph, values, zero, name .. "/mask", "float32")
  local floats = tf.cast(graph, mask, "bool", "float32", name .. "/floats")
  return tf.reduce_sum(graph, floats, { 0 }, name, "float32", false)
end

function Metrics.tensor_positive_count(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_positive_count"
  local values = tensor_metric_values(graph, tensor, name)
  return tensor_count(graph, values, tf.greater, name)
end

Metrics.TensorPositiveCount = Metrics.tensor_positive_count

function Metrics.tensor_negative_count(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_negative_count"
  local values = tensor_metric_values(graph, tensor, name)
  return tensor_count(graph, values, tf.less, name)
end

Metrics.TensorNegativeCount = Metrics.tensor_negative_count

function Metrics.tensor_zero_count(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_zero_count"
  local values = tensor_metric_values(graph, tensor, name)
  return tensor_count(graph, values, tf.equal, name)
end

Metrics.TensorZeroCount = Metrics.tensor_zero_count

function Metrics.tensor_nonzero_count(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_nonzero_count"
  local values = tensor_metric_values(graph, tensor, name)
  return tensor_count(graph, values, tf.not_equal, name)
end

Metrics.TensorNonzeroCount = Metrics.tensor_nonzero_count

function Metrics.tensor_absolute_max(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_absolute_max"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorAbsoluteMax = Metrics.tensor_absolute_max

function Metrics.vector_positive_count(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_positive_count"
  local values = vector_values(graph, vector, name)
  return tensor_count(graph, values, tf.greater, name)
end

Metrics.VectorPositiveCount = Metrics.vector_positive_count

function Metrics.vector_negative_count(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_negative_count"
  local values = vector_values(graph, vector, name)
  return tensor_count(graph, values, tf.less, name)
end

Metrics.VectorNegativeCount = Metrics.vector_negative_count

function Metrics.vector_zero_count(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_zero_count"
  local values = vector_values(graph, vector, name)
  return tensor_count(graph, values, tf.equal, name)
end

Metrics.VectorZeroCount = Metrics.vector_zero_count

function Metrics.vector_nonzero_count(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_nonzero_count"
  local values = vector_values(graph, vector, name)
  return tensor_count(graph, values, tf.not_equal, name)
end

Metrics.VectorNonzeroCount = Metrics.vector_nonzero_count

function Metrics.vector_absolute_max(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_absolute_max"
  local values = vector_values(graph, vector, name)
  return tf.reduce_max(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.VectorAbsoluteMax = Metrics.vector_absolute_max

function Metrics.matrix_positive_count(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_positive_count"
  local values = Ops.flatten(graph, matrix_values(graph, matrix, name),
    name .. "/flat", "float32")
  return tensor_count(graph, values, tf.greater, name)
end

Metrics.MatrixPositiveCount = Metrics.matrix_positive_count

function Metrics.matrix_negative_count(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_negative_count"
  local values = Ops.flatten(graph, matrix_values(graph, matrix, name),
    name .. "/flat", "float32")
  return tensor_count(graph, values, tf.less, name)
end

Metrics.MatrixNegativeCount = Metrics.matrix_negative_count

function Metrics.matrix_zero_count(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_zero_count"
  local values = Ops.flatten(graph, matrix_values(graph, matrix, name),
    name .. "/flat", "float32")
  return tensor_count(graph, values, tf.equal, name)
end

Metrics.MatrixZeroCount = Metrics.matrix_zero_count

function Metrics.matrix_nonzero_count(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_nonzero_count"
  local values = Ops.flatten(graph, matrix_values(graph, matrix, name),
    name .. "/flat", "float32")
  return tensor_count(graph, values, tf.not_equal, name)
end

Metrics.MatrixNonzeroCount = Metrics.matrix_nonzero_count

function Metrics.matrix_entrywise_sum(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_entrywise_sum"
  local values = matrix_values(graph, matrix, name)
  return tf.reduce_sum(graph, values, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixEntrywiseSum = Metrics.matrix_entrywise_sum

function Metrics.vector_sum(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_sum"
  local values = vector_values(graph, vector, name)
  return tf.reduce_sum(graph, values, { 0 }, name, "float32", false)
end

Metrics.VectorSum = Metrics.vector_sum

function Metrics.vector_range(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_range"
  local values = vector_values(graph, vector, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.VectorRange = Metrics.vector_range

function Metrics.vector_absolute_mean(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_absolute_mean"
  local values = vector_values(graph, vector, name)
  return tf.reduce_mean(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.VectorAbsoluteMean = Metrics.vector_absolute_mean

function Metrics.vector_positive_ratio(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_positive_ratio"
  local values = vector_values(graph, vector, name)
  local positive = tf.cast(graph, tf.greater(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/positive", "float32"), "bool",
    "float32", name .. "/positive_float")
  return tf.reduce_mean(graph, positive, { 0 }, name, "float32", false)
end

Metrics.VectorPositiveRatio = Metrics.vector_positive_ratio

function Metrics.vector_negative_ratio(graph, vector, options)
  options = options or {}
  local name = options.name or "vector_negative_ratio"
  local values = vector_values(graph, vector, name)
  local negative = tf.cast(graph, tf.less(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/negative", "float32"), "bool",
    "float32", name .. "/negative_float")
  return tf.reduce_mean(graph, negative, { 0 }, name, "float32", false)
end

Metrics.VectorNegativeRatio = Metrics.vector_negative_ratio

function Metrics.tensor_negative_ratio(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_negative_ratio"
  local values = tensor_metric_values(graph, tensor, name)
  local negative = tf.cast(graph, tf.less(graph, values, tf.constant(graph,
    0, name .. "/zero", "float32"), name .. "/negative", "float32"), "bool",
    "float32", name .. "/negative_float")
  return tf.reduce_mean(graph, negative, { 0 }, name, "float32", false)
end

Metrics.TensorNegativeRatio = Metrics.tensor_negative_ratio

function Metrics.tensor_zero_ratio(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_zero_ratio"
  local values = tensor_metric_values(graph, tensor, name)
  local zero = tf.cast(graph, tf.equal(graph, values, tf.constant(graph, 0,
    name .. "/zero_value", "float32"), name .. "/zero", "float32"), "bool",
    "float32", name .. "/zero_float")
  return tf.reduce_mean(graph, zero, { 0 }, name, "float32", false)
end

Metrics.TensorZeroRatio = Metrics.tensor_zero_ratio

function Metrics.tensor_nonzero_ratio(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_nonzero_ratio"
  local values = tensor_metric_values(graph, tensor, name)
  local nonzero = tf.cast(graph, tf.not_equal(graph, values, tf.constant(graph,
    0, name .. "/zero_value", "float32"), name .. "/nonzero", "float32"),
    "bool", "float32", name .. "/nonzero_float")
  return tf.reduce_mean(graph, nonzero, { 0 }, name, "float32", false)
end

Metrics.TensorNonzeroRatio = Metrics.tensor_nonzero_ratio

function Metrics.tensor_absolute_min(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_absolute_min"
  local values = tensor_metric_values(graph, tensor, name)
  return tf.reduce_min(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.TensorAbsoluteMin = Metrics.tensor_absolute_min

function Metrics.tensor_midrange(graph, tensor, options)
  options = options or {}
  local name = options.name or "tensor_midrange"
  local maximum = Metrics.tensor_max(graph, tensor,
    { name = name .. "/maximum" })
  local minimum = Metrics.tensor_min(graph, tensor,
    { name = name .. "/minimum" })
  local total = tf.add(graph, maximum, minimum, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.TensorMidrange = Metrics.tensor_midrange

function Metrics.matrix_zero_ratio(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_zero_ratio"
  local values = matrix_values(graph, matrix, name)
  local zero = tf.cast(graph, tf.equal(graph, values, tf.constant(graph, 0,
    name .. "/zero_value", "float32"), name .. "/zero", "float32"), "bool",
    "float32", name .. "/zero_float")
  return tf.reduce_mean(graph, zero, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixZeroRatio = Metrics.matrix_zero_ratio

function Metrics.matrix_nonzero_ratio(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_nonzero_ratio"
  local values = matrix_values(graph, matrix, name)
  local nonzero = tf.cast(graph, tf.not_equal(graph, values, tf.constant(graph,
    0, name .. "/zero_value", "float32"), name .. "/nonzero", "float32"),
    "bool", "float32", name .. "/nonzero_float")
  return tf.reduce_mean(graph, nonzero, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixNonzeroRatio = Metrics.matrix_nonzero_ratio

function Metrics.matrix_midrange(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_midrange"
  local values = matrix_values(graph, matrix, name)
  local maximum = tf.reduce_max(graph, values, { 0, 1 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0, 1 }, name .. "/minimum",
    "float32", false)
  local total = tf.add(graph, maximum, minimum, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.MatrixMidrange = Metrics.matrix_midrange

function Metrics.matrix_absolute_min(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_absolute_min"
  local values = matrix_values(graph, matrix, name)
  return tf.reduce_min(graph, tf.abs(graph, values, name .. "/absolute",
    "float32"), { 0, 1 }, name, "float32", false)
end

Metrics.MatrixAbsoluteMin = Metrics.matrix_absolute_min

function Metrics.matrix_range(graph, matrix, options)
  options = options or {}
  local name = options.name or "matrix_range"
  local values = matrix_values(graph, matrix, name)
  local maximum = tf.reduce_max(graph, values, { 0, 1 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0, 1 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.MatrixRange = Metrics.matrix_range

local function curve_metric_values(graph, y_true, y_prediction, name)
  local targets = tf.cast(graph, Ops.flatten(graph, tf.cast(graph, y_true,
    y_true.dtype or "float32", "float32", name .. "/y_true_int"),
    name .. "/y_true", "float32"), "float32", "float32",
    name .. "/y_true_flat")
  local predictions = tf.cast(graph, Ops.flatten(graph, tf.cast(graph,
    y_prediction, y_prediction.dtype or "float32", "float32",
    name .. "/y_prediction_int"), name .. "/y_prediction", "float32"),
    "float32", "float32", name .. "/y_prediction_flat")
  local difference = tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
  return targets, predictions, difference
end

function Metrics.curve_mae(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_mae"
  local _, _, difference = curve_metric_values(graph, y_true, y_prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveMAE = Metrics.curve_mae

function Metrics.curve_mse(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_mse"
  local _, _, difference = curve_metric_values(graph, y_true, y_prediction,
    name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Metrics.CurveMSE = Metrics.curve_mse

function Metrics.curve_rmse(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_rmse"
  local _, _, difference = curve_metric_values(graph, y_true, y_prediction,
    name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.CurveRMSE = Metrics.curve_rmse

function Metrics.curve_mape(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_mape"
  local targets, _, difference = curve_metric_values(graph, y_true,
    y_prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Metrics.CurveMAPE = Metrics.curve_mape

function Metrics.curve_smape(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_smape"
  local targets, predictions, difference = curve_metric_values(graph, y_true,
    y_prediction, name)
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

Metrics.CurveSMAPE = Metrics.curve_smape

function Metrics.curve_bias(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_bias"
  local _, _, difference = curve_metric_values(graph, y_true, y_prediction,
    name)
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.CurveBias = Metrics.curve_bias

function Metrics.curve_max_abs_error(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_max_abs_error"
  local _, _, difference = curve_metric_values(graph, y_true, y_prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveMaxAbsError = Metrics.curve_max_abs_error

function Metrics.curve_r2_score(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_r2_score"
  local targets, _, difference = curve_metric_values(graph, y_true,
    y_prediction, name)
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, residual, denominator, name .. "/ratio", "float32"), name,
    "float32")
end

Metrics.CurveR2Score = Metrics.curve_r2_score

function Metrics.curve_explained_variance(graph, y_true, y_prediction,
    options)
  options = options or {}
  local name = options.name or "curve_explained_variance"
  local targets, _, difference = curve_metric_values(graph, y_true,
    y_prediction, name)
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, error_variance, denominator, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.CurveExplainedVariance = Metrics.curve_explained_variance

function Metrics.curve_msle(graph, y_true, y_prediction, options)
  options = options or {}
  local name = options.name or "curve_msle"
  local targets, predictions = curve_metric_values(graph, y_true,
    y_prediction, name)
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

Metrics.CurveMSLE = Metrics.curve_msle

local function vector_metric_values(graph, target, prediction, name)
  local targets = vector_values(graph, target, name .. "/target")
  local predictions = vector_values(graph, prediction, name .. "/prediction")
  return targets, predictions, tf.sub(graph, predictions, targets,
    name .. "/difference", "float32")
end

function Metrics.vector_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_mae"
  local _, _, difference = vector_metric_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.VectorMAE = Metrics.vector_mae

function Metrics.vector_mse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_mse"
  local _, _, difference = vector_metric_values(graph, target, prediction,
    name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Metrics.VectorMSE = Metrics.vector_mse

function Metrics.vector_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_rmse"
  local _, _, difference = vector_metric_values(graph, target, prediction,
    name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.VectorRMSE = Metrics.vector_rmse

function Metrics.vector_mape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_mape"
  local targets, _, difference = vector_metric_values(graph, target,
    prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Metrics.VectorMAPE = Metrics.vector_mape

function Metrics.vector_smape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_smape"
  local targets, predictions, difference = vector_metric_values(graph,
    target, prediction, name)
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

Metrics.VectorSMAPE = Metrics.vector_smape

function Metrics.matrix_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_mae"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixMAE = Metrics.matrix_mae

function Metrics.matrix_mse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_mse"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixMSE = Metrics.matrix_mse

function Metrics.matrix_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_rmse"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0, 1 }, name .. "/mean", "float32",
    false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.MatrixRMSE = Metrics.matrix_rmse

function Metrics.matrix_mape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_mape"
  local targets, _, difference = matrix_pair_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixMAPE = Metrics.matrix_mape

function Metrics.matrix_smape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_smape"
  local targets, predictions, difference = matrix_pair_values(graph, target,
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

Metrics.MatrixSMAPE = Metrics.matrix_smape

function Metrics.tensor_mae(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_mae"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.TensorMAE = Metrics.tensor_mae

function Metrics.tensor_mse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_mse"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  local squared = tf.square(graph, difference, name .. "/squared", "float32")
  return tf.reduce_mean(graph, squared, { 0 }, name, "float32", false)
end

Metrics.TensorMSE = Metrics.tensor_mse

function Metrics.tensor_rmse(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_rmse"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  local mean = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name .. "/mean", "float32", false)
  return tf.sqrt(graph, mean, name, "float32")
end

Metrics.TensorRMSE = Metrics.tensor_rmse

function Metrics.tensor_mape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_mape"
  local targets, _, difference = tensor_pair_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  local denominator = tf.add(graph, tf.abs(graph, targets,
    name .. "/target_absolute", "float32"), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/denominator", "float32")
  local ratio = tf.div(graph, absolute, denominator, name .. "/ratio",
    "float32")
  return tf.reduce_mean(graph, ratio, { 0 }, name, "float32", false)
end

Metrics.TensorMAPE = Metrics.tensor_mape

function Metrics.tensor_smape(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_smape"
  local targets, predictions, difference = tensor_pair_values(graph, target,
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

Metrics.TensorSMAPE = Metrics.tensor_smape

function Metrics.vector_bias(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_bias"
  local _, _, difference = vector_metric_values(graph, target, prediction,
    name)
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.VectorBias = Metrics.vector_bias

function Metrics.vector_max_abs_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_max_abs_error"
  local _, _, difference = vector_metric_values(graph, target, prediction,
    name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.VectorMaxAbsError = Metrics.vector_max_abs_error

function Metrics.vector_r2_score(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_r2_score"
  local targets, _, difference = vector_metric_values(graph, target,
    prediction, name)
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, residual, denominator, name .. "/ratio", "float32"), name,
    "float32")
end

Metrics.VectorR2Score = Metrics.vector_r2_score

function Metrics.vector_explained_variance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "vector_explained_variance"
  local targets, _, difference = vector_metric_values(graph, target,
    prediction, name)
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, error_variance, denominator, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.VectorExplainedVariance = Metrics.vector_explained_variance

function Metrics.vector_msle(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "vector_msle"
  local targets, predictions = vector_metric_values(graph, target, prediction,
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

Metrics.VectorMSLE = Metrics.vector_msle

function Metrics.matrix_bias(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_bias"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, difference, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixBias = Metrics.matrix_bias

function Metrics.matrix_max_abs_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_max_abs_error"
  local _, _, difference = matrix_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0, 1 }, name, "float32", false)
end

Metrics.MatrixMaxAbsError = Metrics.matrix_max_abs_error

function Metrics.matrix_r2_score(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_r2_score"
  local targets, _, difference = matrix_pair_values(graph, target, prediction,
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, residual, denominator, name .. "/ratio", "float32"), name,
    "float32")
end

Metrics.MatrixR2Score = Metrics.matrix_r2_score

function Metrics.matrix_explained_variance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "matrix_explained_variance"
  local targets, _, difference = matrix_pair_values(graph, target, prediction,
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, error_variance, denominator, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.MatrixExplainedVariance = Metrics.matrix_explained_variance

function Metrics.matrix_msle(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "matrix_msle"
  local targets, predictions = matrix_pair_values(graph, target, prediction,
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

Metrics.MatrixMSLE = Metrics.matrix_msle

function Metrics.tensor_bias(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_bias"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.TensorBias = Metrics.tensor_bias

function Metrics.tensor_max_abs_error(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_max_abs_error"
  local _, _, difference = tensor_pair_values(graph, target, prediction, name)
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_max(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.TensorMaxAbsError = Metrics.tensor_max_abs_error

function Metrics.tensor_r2_score(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_r2_score"
  local targets, _, difference = tensor_pair_values(graph, target, prediction,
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, residual, denominator, name .. "/ratio", "float32"), name,
    "float32")
end

Metrics.TensorR2Score = Metrics.tensor_r2_score

function Metrics.tensor_explained_variance(graph, target, prediction,
    options)
  options = options or {}
  local name = options.name or "tensor_explained_variance"
  local targets, _, difference = tensor_pair_values(graph, target, prediction,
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
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    tf.div(graph, error_variance, denominator, name .. "/ratio", "float32"),
    name, "float32")
end

Metrics.TensorExplainedVariance = Metrics.tensor_explained_variance

function Metrics.tensor_msle(graph, target, prediction, options)
  options = options or {}
  local name = options.name or "tensor_msle"
  local targets, predictions = tensor_pair_values(graph, target, prediction,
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

Metrics.TensorMSLE = Metrics.tensor_msle

local function point_distance_values(graph, points, options, name)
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
  local identity = embedding_metric_identity(graph, size, name .. "/identity")
  local mask = tf.sub(graph, tf.constant(graph, 1, name .. "/one", "float32"),
    identity, name .. "/mask", "float32")
  return distances, mask
end

function Metrics.point_distance_mean(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_mean"
  local distances, mask = point_distance_values(graph, points, options, name)
  local total = tf.reduce_sum(graph, tf.mul(graph, distances, mask,
    name .. "/product", "float32"), { 0, 1 }, name .. "/total", "float32",
    false)
  local count = tf.reduce_sum(graph, mask, { 0, 1 }, name .. "/count",
    "float32", false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/mean_epsilon", "float32"), name .. "/safe_count", "float32")
  return tf.div(graph, total, count, name, "float32")
end

Metrics.PointDistanceMean = Metrics.point_distance_mean

function Metrics.point_distance_variance(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_variance"
  local distances, mask = point_distance_values(graph, points, options, name)
  local mean = Metrics.point_distance_mean(graph, points,
    { num_points = options.num_points, name = name .. "/mean" })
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

Metrics.PointDistanceVariance = Metrics.point_distance_variance

function Metrics.point_distance_std(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_std"
  local variance = Metrics.point_distance_variance(graph, points,
    { num_points = options.num_points, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.PointDistanceStd = Metrics.point_distance_std

function Metrics.point_distance_max(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_max"
  local distances, mask = point_distance_values(graph, points, options, name)
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  local masked = tf.where(graph, condition, distances, tf.constant(graph,
    -1e9, name .. "/large_negative", "float32"), name .. "/masked", "float32")
  return tf.reduce_max(graph, masked, { 0, 1 }, name, "float32", false)
end

Metrics.PointDistanceMax = Metrics.point_distance_max

function Metrics.point_distance_min(graph, points, options)
  options = options or {}
  local name = options.name or "point_distance_min"
  local distances, mask = point_distance_values(graph, points, options, name)
  local condition = tf.greater(graph, mask, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/mask_bool", "float32")
  local masked = tf.where(graph, condition, distances, tf.constant(graph,
    1e9, name .. "/large_positive", "float32"), name .. "/masked", "float32")
  return tf.reduce_min(graph, masked, { 0, 1 }, name, "float32", false)
end

Metrics.PointDistanceMin = Metrics.point_distance_min

local function point_geometry_values(graph, points, options, name)
  local size = options.num_points
  if type(size) ~= "number" or size < 1 then
    error(name .. " requires options.num_points >= 1", 3)
  end
  return tf.cast(graph, points, points.dtype or "float32", "float32",
    name .. "/points")
end

function Metrics.point_centroid_norm(graph, points, options)
  options = options or {}
  local name = options.name or "point_centroid_norm"
  local values = point_geometry_values(graph, points, options, name)
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, centroid,
    name .. "/centroid_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Metrics.PointCentroidNorm = Metrics.point_centroid_norm

function Metrics.point_spread(graph, points, options)
  options = options or {}
  local name = options.name or "point_spread"
  local values = point_geometry_values(graph, points, options, name)
  local centroid = tf.reduce_mean(graph, values, { 0 }, name .. "/centroid",
    "float32", false)
  local centered = tf.sub(graph, values, centroid, name .. "/centered",
    "float32")
  local squared_distance = tf.reduce_sum(graph, tf.square(graph, centered,
    name .. "/centered_squared", "float32"), { 1 },
    name .. "/squared_distance", "float32", false)
  return tf.reduce_mean(graph, squared_distance, { 0 }, name, "float32", false)
end

Metrics.PointSpread = Metrics.point_spread

function Metrics.point_radius_max(graph, points, options)
  options = options or {}
  local name = options.name or "point_radius_max"
  local values = point_geometry_values(graph, points, options, name)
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

Metrics.PointRadiusMax = Metrics.point_radius_max

function Metrics.point_bbox_diagonal(graph, points, options)
  options = options or {}
  local name = options.name or "point_bbox_diagonal"
  local values = point_geometry_values(graph, points, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  local extent = tf.sub(graph, maximum, minimum, name .. "/extent", "float32")
  return tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph, extent,
    name .. "/extent_squared", "float32"), { 0 },
    name .. "/squared_sum", "float32", false), name, "float32")
end

Metrics.PointBBoxDiagonal = Metrics.point_bbox_diagonal

function Metrics.point_bbox_volume(graph, points, options)
  options = options or {}
  local name = options.name or "point_bbox_volume"
  local values = point_geometry_values(graph, points, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 }, name .. "/minimum",
    "float32", false)
  local extent = tf.sub(graph, maximum, minimum, name .. "/extent", "float32")
  return tf.reduce_prod(graph, extent, { 0 }, name, "float32", false)
end

Metrics.PointBBoxVolume = Metrics.point_bbox_volume

local function point_neighbor_values(graph, points, options, name, nearest)
  local distances, mask = point_distance_values(graph, points, options, name)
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

function Metrics.point_nearest_neighbor_mean(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_mean"
  local values = point_neighbor_values(graph, points, options, name, true)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.PointNearestNeighborMean = Metrics.point_nearest_neighbor_mean

function Metrics.point_nearest_neighbor_min(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_min"
  local values = point_neighbor_values(graph, points, options, name, true)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.PointNearestNeighborMin = Metrics.point_nearest_neighbor_min

function Metrics.point_nearest_neighbor_max(graph, points, options)
  options = options or {}
  local name = options.name or "point_nearest_neighbor_max"
  local values = point_neighbor_values(graph, points, options, name, true)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.PointNearestNeighborMax = Metrics.point_nearest_neighbor_max

function Metrics.point_farthest_neighbor_mean(graph, points, options)
  options = options or {}
  local name = options.name or "point_farthest_neighbor_mean"
  local values = point_neighbor_values(graph, points, options, name, false)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.PointFarthestNeighborMean = Metrics.point_farthest_neighbor_mean

function Metrics.point_farthest_neighbor_min(graph, points, options)
  options = options or {}
  local name = options.name or "point_farthest_neighbor_min"
  local values = point_neighbor_values(graph, points, options, name, false)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.PointFarthestNeighborMin = Metrics.point_farthest_neighbor_min

local function curve_polygon_values(graph, x, y, options, name)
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

function Metrics.curve_signed_area(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_signed_area"
  local x_previous, x_next, y_previous, y_next = curve_polygon_values(graph,
    x, y, options, name)
  local cross = tf.sub(graph, tf.mul(graph, x_previous, y_next,
    name .. "/forward", "float32"), tf.mul(graph, x_next, y_previous,
    name .. "/backward", "float32"), name .. "/cross", "float32")
  local total = tf.reduce_sum(graph, cross, { 0 }, name .. "/total",
    "float32", false)
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.CurveSignedArea = Metrics.curve_signed_area

function Metrics.curve_centroid_x(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_x"
  local _, _, _, _, x_values = curve_polygon_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, x_values, { 0 }, name, "float32", false)
end

Metrics.CurveCentroidX = Metrics.curve_centroid_x

function Metrics.curve_centroid_y(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_y"
  local _, _, _, _, _, y_values = curve_polygon_values(graph, x, y, options,
    name)
  return tf.reduce_mean(graph, y_values, { 0 }, name, "float32", false)
end

Metrics.CurveCentroidY = Metrics.curve_centroid_y

function Metrics.curve_centroid_norm(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_norm"
  local centroid_x = Metrics.curve_centroid_x(graph, x, y,
    { length = options.length, name = name .. "/centroid_x" })
  local centroid_y = Metrics.curve_centroid_y(graph, x, y,
    { length = options.length, name = name .. "/centroid_y" })
  local squared = tf.add(graph, tf.square(graph, centroid_x,
    name .. "/x_squared", "float32"), tf.square(graph, centroid_y,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.sqrt(graph, squared, name, "float32")
end

Metrics.CurveCentroidNorm = Metrics.curve_centroid_norm

function Metrics.curve_bbox_area(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_area"
  local _, _, _, _, x_values, y_values = curve_polygon_values(graph, x, y,
    options, name)
  local x_extent = tf.sub(graph, tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false), tf.reduce_min(graph, x_values,
    { 0 }, name .. "/x_minimum", "float32", false), name .. "/x_extent",
    "float32")
  local y_extent = tf.sub(graph, tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false), tf.reduce_min(graph, y_values,
    { 0 }, name .. "/y_minimum", "float32", false), name .. "/y_extent",
    "float32")
  return tf.mul(graph, x_extent, y_extent, name, "float32")
end

Metrics.CurveBBoxArea = Metrics.curve_bbox_area

local function curve_bbox_extent_values(graph, x, y, options, name)
  local _, _, _, _, x_values, y_values = curve_polygon_values(graph, x, y,
    options, name)
  local x_extent = tf.sub(graph, tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false), tf.reduce_min(graph, x_values,
    { 0 }, name .. "/x_minimum", "float32", false), name .. "/x_extent",
    "float32")
  local y_extent = tf.sub(graph, tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false), tf.reduce_min(graph, y_values,
    { 0 }, name .. "/y_minimum", "float32", false), name .. "/y_extent",
    "float32")
  return x_extent, y_extent
end

function Metrics.curve_bbox_width(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_width"
  local x_extent = curve_bbox_extent_values(graph, x, y, options, name)
  return tf.abs(graph, x_extent, name, "float32")
end

Metrics.CurveBBoxWidth = Metrics.curve_bbox_width

function Metrics.curve_bbox_height(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_height"
  local _, y_extent = curve_bbox_extent_values(graph, x, y, options, name)
  return tf.abs(graph, y_extent, name, "float32")
end

Metrics.CurveBBoxHeight = Metrics.curve_bbox_height

function Metrics.curve_bbox_perimeter(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_perimeter"
  local x_extent, y_extent = curve_bbox_extent_values(graph, x, y, options,
    name)
  local total = tf.add(graph, x_extent, y_extent, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 2, name .. "/two", "float32"),
    name, "float32")
end

Metrics.CurveBBoxPerimeter = Metrics.curve_bbox_perimeter

function Metrics.curve_bbox_diagonal(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_diagonal"
  local x_extent, y_extent = curve_bbox_extent_values(graph, x, y, options,
    name)
  local squared = tf.add(graph, tf.square(graph, x_extent,
    name .. "/x_squared", "float32"), tf.square(graph, y_extent,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.sqrt(graph, squared, name, "float32")
end

Metrics.CurveBBoxDiagonal = Metrics.curve_bbox_diagonal

function Metrics.curve_bbox_aspect_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_aspect_ratio"
  local x_extent, y_extent = curve_bbox_extent_values(graph, x, y, options,
    name)
  local maximum = tf.maximum(graph, x_extent, y_extent, name .. "/maximum",
    "float32")
  local minimum = tf.minimum(graph, x_extent, y_extent, name .. "/minimum",
    "float32")
  minimum = tf.maximum(graph, minimum, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_minimum", "float32")
  return tf.div(graph, maximum, minimum, name, "float32")
end

Metrics.CurveBBoxAspectRatio = Metrics.curve_bbox_aspect_ratio

local function curve_segment_lengths(graph, x, y, options, name)
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/segment_x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/segment_y_squared", "float32"), name .. "/segment_squared_sum",
    "float32")
  return tf.sqrt(graph, squared, name .. "/segment_lengths", "float32")
end

function Metrics.curve_segment_length_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_mean"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  return tf.reduce_mean(graph, lengths, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthMean = Metrics.curve_segment_length_mean

function Metrics.curve_segment_length_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_max"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  return tf.reduce_max(graph, lengths, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthMax = Metrics.curve_segment_length_max

function Metrics.curve_segment_length_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_min"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  return tf.reduce_min(graph, lengths, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthMin = Metrics.curve_segment_length_min

function Metrics.curve_segment_length_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_variance"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, lengths, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, lengths, mean,
    name .. "/variance_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthVariance = Metrics.curve_segment_length_variance

function Metrics.curve_segment_length_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_std"
  local variance = Metrics.curve_segment_length_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveSegmentLengthStd = Metrics.curve_segment_length_std

function Metrics.curve_segment_length_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_range"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, lengths, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, lengths, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSegmentLengthRange = Metrics.curve_segment_length_range

function Metrics.curve_segment_length_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_ratio"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, lengths, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.add(graph, tf.reduce_min(graph, lengths, { 0 },
    name .. "/minimum", "float32", false), tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_minimum", "float32")
  return tf.div(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSegmentLengthRatio = Metrics.curve_segment_length_ratio

function Metrics.curve_segment_length_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_cv"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, lengths, { 0 }, name .. "/mean",
    "float32", false)
  local standard_deviation = Metrics.curve_segment_length_std(graph, x, y,
    { length = options.length, name = name .. "/std" })
  mean = tf.add(graph, mean, tf.constant(graph, 1e-12, name .. "/epsilon",
    "float32"), name .. "/safe_mean", "float32")
  return tf.div(graph, standard_deviation, mean, name, "float32")
end

Metrics.CurveSegmentLengthCV = Metrics.curve_segment_length_cv

function Metrics.curve_segment_length_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_energy"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, lengths, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthEnergy = Metrics.curve_segment_length_energy

function Metrics.curve_segment_length_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_mad"
  local lengths = curve_segment_lengths(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, lengths, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.abs(graph, tf.sub(graph, lengths, mean,
    name .. "/difference", "float32"), name .. "/absolute", "float32")
  return tf.reduce_mean(graph, difference, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentLengthMAD = Metrics.curve_segment_length_mad

function Metrics.curve_curvature_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_variance"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, curvature, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, curvature, mean,
    name .. "/variance_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureVariance = Metrics.curve_curvature_variance

function Metrics.curve_curvature_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_range"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, curvature, { 0 }, name .. "/maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, curvature, { 0 }, name .. "/minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveCurvatureRange = Metrics.curve_curvature_range

function Metrics.curve_curvature_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_absolute_mean"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  local absolute = tf.abs(graph, curvature, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureAbsoluteMean = Metrics.curve_curvature_absolute_mean

function Metrics.curve_curvature_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_energy"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, curvature, name .. "/squared",
    "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureEnergy = Metrics.curve_curvature_energy

function Metrics.curve_curvature_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_mad"
  local curvature = curve_curvature_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, curvature, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, curvature, mean,
    name .. "/mad_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveCurvatureMAD = Metrics.curve_curvature_mad

function Metrics.curve_slope_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_range"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, slopes, { 0 }, name .. "/stats_maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, slopes, { 0 }, name .. "/stats_minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSlopeRange = Metrics.curve_slope_range

function Metrics.curve_slope_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_absolute_mean"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local absolute = tf.abs(graph, slopes, name .. "/stats_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSlopeAbsoluteMean = Metrics.curve_slope_absolute_mean

function Metrics.curve_slope_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_energy"
  local slopes = curve_slope_values(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, slopes,
    name .. "/stats_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSlopeEnergy = Metrics.curve_slope_energy

function Metrics.curve_slope_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_mad"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, slopes, { 0 }, name .. "/stats_mean",
    "float32", false)
  local difference = tf.sub(graph, slopes, mean, name .. "/stats_difference",
    "float32")
  local absolute = tf.abs(graph, difference, name .. "/stats_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSlopeMAD = Metrics.curve_slope_mad

function Metrics.curve_slope_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_cv"
  local slopes = curve_slope_values(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, slopes, { 0 }, name .. "/stats_mean",
    "float32", false)
  local difference = tf.sub(graph, slopes, mean, name .. "/stats_difference",
    "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/stats_squared", "float32"), { 0 }, name .. "/stats_variance",
    "float32", false)
  local standard_deviation = tf.sqrt(graph, variance, name .. "/stats_std",
    "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/stats_absolute_mean", "float32"), tf.constant(graph, 1e-12,
    name .. "/stats_epsilon", "float32"), name .. "/stats_denominator",
    "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveSlopeCV = Metrics.curve_slope_cv

local function curve_turning_angles(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local previous_indices, next_indices = {}, {}
  for index = 0, length - 3 do
    previous_indices[#previous_indices + 1] = index
    next_indices[#next_indices + 1] = index + 1
  end
  local previous_index = tf.constant(graph, previous_indices,
    name .. "/turning_previous_indices", "int32")
  local next_index = tf.constant(graph, next_indices,
    name .. "/turning_next_indices", "int32")
  local x_previous = tf.gather(graph, x_difference, previous_index, 0,
    name .. "/turning_x_previous", "float32", "int32")
  local y_previous = tf.gather(graph, y_difference, previous_index, 0,
    name .. "/turning_y_previous", "float32", "int32")
  local x_next = tf.gather(graph, x_difference, next_index, 0,
    name .. "/turning_x_next", "float32", "int32")
  local y_next = tf.gather(graph, y_difference, next_index, 0,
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
  local cosine = tf.div(graph, dot, denominator, name .. "/turning_cosine",
    "float32")
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/turning_one", "float32"), name .. "/turning_cosine_min",
    "float32"), tf.constant(graph, -1, name .. "/turning_minus_one",
    "float32"), name .. "/turning_cosine_clamped", "float32")
  return vector_acos(graph, cosine, name .. "/turning_angle")
end

function Metrics.curve_turning_angle_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_mean"
  local angles = curve_turning_angles(graph, x, y, options, name)
  return tf.reduce_mean(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleMean = Metrics.curve_turning_angle_mean

function Metrics.curve_turning_angle_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_max"
  local angles = curve_turning_angles(graph, x, y, options, name)
  return tf.reduce_max(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleMax = Metrics.curve_turning_angle_max

function Metrics.curve_turning_angle_sum(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_sum"
  local angles = curve_turning_angles(graph, x, y, options, name)
  return tf.reduce_sum(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleSum = Metrics.curve_turning_angle_sum

function Metrics.curve_turning_angle_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_variance"
  local angles = curve_turning_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/variance_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/variance_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleVariance = Metrics.curve_turning_angle_variance

function Metrics.curve_turning_angle_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_std"
  local variance = Metrics.curve_turning_angle_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveTurningAngleStd = Metrics.curve_turning_angle_std

function Metrics.curve_turning_angle_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_min"
  local angles = curve_turning_angles(graph, x, y, options, name)
  return tf.reduce_min(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleMin = Metrics.curve_turning_angle_min

function Metrics.curve_turning_angle_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_energy"
  local angles = curve_turning_angles(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, angles,
    name .. "/angle_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleEnergy = Metrics.curve_turning_angle_energy

function Metrics.curve_turning_angle_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_mad"
  local angles = curve_turning_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/angle_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/angle_stat_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveTurningAngleMAD = Metrics.curve_turning_angle_mad

function Metrics.curve_turning_angle_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_cv"
  local angles = curve_turning_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/angle_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/angle_stat_squared", "float32"), { 0 },
    name .. "/angle_stat_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/angle_stat_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/angle_stat_absolute_mean", "float32"), tf.constant(graph, 1e-12,
    name .. "/angle_stat_epsilon", "float32"), name .. "/angle_stat_denominator",
    "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveTurningAngleCV = Metrics.curve_turning_angle_cv

function Metrics.curve_turning_angle_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_range"
  local angles = curve_turning_angles(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, angles, { 0 },
    name .. "/angle_stat_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, angles, { 0 },
    name .. "/angle_stat_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveTurningAngleRange = Metrics.curve_turning_angle_range

local function curve_segment_angles(graph, x, y, options, name)
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  return tf.atan2(graph, y_difference, x_difference,
    name .. "/segment_angle", "float32")
end

function Metrics.curve_segment_angle_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_mean"
  local angles = curve_segment_angles(graph, x, y, options, name)
  return tf.reduce_mean(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleMean = Metrics.curve_segment_angle_mean

function Metrics.curve_segment_angle_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_max"
  local angles = curve_segment_angles(graph, x, y, options, name)
  return tf.reduce_max(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleMax = Metrics.curve_segment_angle_max

function Metrics.curve_segment_angle_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_min"
  local angles = curve_segment_angles(graph, x, y, options, name)
  return tf.reduce_min(graph, angles, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleMin = Metrics.curve_segment_angle_min

function Metrics.curve_segment_angle_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_variance"
  local angles = curve_segment_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/angle_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/angle_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleVariance = Metrics.curve_segment_angle_variance

function Metrics.curve_segment_angle_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_std"
  local variance = Metrics.curve_segment_angle_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveSegmentAngleStd = Metrics.curve_segment_angle_std

function Metrics.curve_segment_angle_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_range"
  local angles = curve_segment_angles(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, angles, { 0 },
    name .. "/angle_stat_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, angles, { 0 },
    name .. "/angle_stat_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSegmentAngleRange = Metrics.curve_segment_angle_range

function Metrics.curve_segment_angle_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_energy"
  local angles = curve_segment_angles(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, angles,
    name .. "/angle_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleEnergy = Metrics.curve_segment_angle_energy

function Metrics.curve_segment_angle_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_mad"
  local angles = curve_segment_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/angle_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/angle_stat_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleMAD = Metrics.curve_segment_angle_mad

function Metrics.curve_segment_angle_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_cv"
  local angles = curve_segment_angles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, angles, { 0 }, name .. "/angle_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, angles, mean,
    name .. "/angle_stat_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/angle_stat_squared", "float32"), { 0 },
    name .. "/angle_stat_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/angle_stat_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/angle_stat_absolute_mean", "float32"), tf.constant(graph, 1e-12,
    name .. "/angle_stat_epsilon", "float32"),
    name .. "/angle_stat_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveSegmentAngleCV = Metrics.curve_segment_angle_cv

function Metrics.curve_segment_angle_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_angle_absolute_mean"
  local angles = curve_segment_angles(graph, x, y, options, name)
  local absolute = tf.abs(graph, angles, name .. "/angle_stat_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSegmentAngleAbsoluteMean =
  Metrics.curve_segment_angle_absolute_mean

local function curve_speeds(graph, x, y, options, name)
  local x_difference, y_difference = curve_values(graph, x, y, options, name)
  local absolute_x = tf.abs(graph, x_difference, name .. "/speed_absolute_x",
    "float32")
  local safe_x = tf.where(graph, tf.greater(graph, absolute_x,
    tf.constant(graph, 0, name .. "/speed_zero", "float32"),
    name .. "/speed_nonzero", "float32"), absolute_x, tf.constant(graph,
    1e-12, name .. "/speed_epsilon", "float32"), name .. "/speed_safe_x",
    "float32")
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/speed_x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/speed_y_squared", "float32"), name .. "/speed_squared_sum",
    "float32")
  local length = tf.sqrt(graph, squared, name .. "/speed_length", "float32")
  return tf.div(graph, length, safe_x, name .. "/speeds", "float32")
end

function Metrics.curve_speed_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_mean"
  local speeds = curve_speeds(graph, x, y, options, name)
  return tf.reduce_mean(graph, speeds, { 0 }, name, "float32", false)
end

Metrics.CurveSpeedMean = Metrics.curve_speed_mean

function Metrics.curve_speed_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_max"
  local speeds = curve_speeds(graph, x, y, options, name)
  return tf.reduce_max(graph, speeds, { 0 }, name, "float32", false)
end

Metrics.CurveSpeedMax = Metrics.curve_speed_max

function Metrics.curve_speed_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_min"
  local speeds = curve_speeds(graph, x, y, options, name)
  return tf.reduce_min(graph, speeds, { 0 }, name, "float32", false)
end

Metrics.CurveSpeedMin = Metrics.curve_speed_min

function Metrics.curve_speed_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_variance"
  local speeds = curve_speeds(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, speeds, { 0 }, name .. "/speed_mean",
    "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/speed_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/speed_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSpeedVariance = Metrics.curve_speed_variance

function Metrics.curve_speed_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_std"
  local variance = Metrics.curve_speed_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveSpeedStd = Metrics.curve_speed_std

function Metrics.curve_speed_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_range"
  local speeds = curve_speeds(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, speeds, { 0 }, name .. "/speed_stat_maximum",
    "float32", false)
  local minimum = tf.reduce_min(graph, speeds, { 0 }, name .. "/speed_stat_minimum",
    "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSpeedRange = Metrics.curve_speed_range

function Metrics.curve_speed_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_energy"
  local speeds = curve_speeds(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, speeds,
    name .. "/speed_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSpeedEnergy = Metrics.curve_speed_energy

function Metrics.curve_speed_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_mad"
  local speeds = curve_speeds(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, speeds, { 0 }, name .. "/speed_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/speed_stat_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/speed_stat_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSpeedMAD = Metrics.curve_speed_mad

function Metrics.curve_speed_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_cv"
  local speeds = curve_speeds(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, speeds, { 0 }, name .. "/speed_stat_mean",
    "float32", false)
  local difference = tf.sub(graph, speeds, mean,
    name .. "/speed_stat_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/speed_stat_squared", "float32"), { 0 },
    name .. "/speed_stat_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/speed_stat_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/speed_stat_absolute_mean", "float32"), tf.constant(graph, 1e-12,
    name .. "/speed_stat_epsilon", "float32"),
    name .. "/speed_stat_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveSpeedCV = Metrics.curve_speed_cv

function Metrics.curve_speed_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_ratio"
  local speeds = curve_speeds(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, speeds, { 0 },
    name .. "/speed_stat_maximum", "float32", false)
  local mean = tf.add(graph, tf.reduce_mean(graph, speeds, { 0 },
    name .. "/speed_stat_mean", "float32", false), tf.constant(graph, 1e-12,
    name .. "/speed_stat_epsilon", "float32"), name .. "/speed_stat_safe_mean",
    "float32")
  return tf.div(graph, maximum, mean, name, "float32")
end

Metrics.CurveSpeedRatio = Metrics.curve_speed_ratio

local function curve_accelerations(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 3 then
    error(name .. " requires options.length >= 3", 3)
  end
  local speeds = curve_speeds(graph, x, y, options, name)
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
    name .. "/accel_previous", "float32", "int32")
  local following = tf.gather(graph, speeds, next_index, 0,
    name .. "/accel_next", "float32", "int32")
  return tf.sub(graph, following, previous, name .. "/accelerations",
    "float32")
end

function Metrics.curve_acceleration_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_mean"
  local values = curve_accelerations(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationMean = Metrics.curve_acceleration_mean

function Metrics.curve_acceleration_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_max"
  local values = curve_accelerations(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationMax = Metrics.curve_acceleration_max

function Metrics.curve_acceleration_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_min"
  local values = curve_accelerations(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationMin = Metrics.curve_acceleration_min

function Metrics.curve_acceleration_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_variance"
  local values = curve_accelerations(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/accel_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationVariance = Metrics.curve_acceleration_variance

function Metrics.curve_acceleration_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_std"
  local variance = Metrics.curve_acceleration_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveAccelerationStd = Metrics.curve_acceleration_std

function Metrics.curve_acceleration_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_range"
  local values = curve_accelerations(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/accel_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/accel_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveAccelerationRange = Metrics.curve_acceleration_range

function Metrics.curve_acceleration_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_energy"
  local values = curve_accelerations(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/accel_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationEnergy = Metrics.curve_acceleration_energy

function Metrics.curve_acceleration_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_mad"
  local values = curve_accelerations(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/accel_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationMAD = Metrics.curve_acceleration_mad

function Metrics.curve_acceleration_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_cv"
  local values = curve_accelerations(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/accel_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/accel_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/accel_metric_squared", "float32"), { 0 },
    name .. "/accel_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/accel_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/accel_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/accel_metric_epsilon", "float32"),
    name .. "/accel_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveAccelerationCV = Metrics.curve_acceleration_cv

function Metrics.curve_acceleration_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_acceleration_absolute_mean"
  local values = curve_accelerations(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/accel_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveAccelerationAbsoluteMean =
  Metrics.curve_acceleration_absolute_mean

local function curve_jerks(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 4 then
    error(name .. " requires options.length >= 4", 3)
  end
  local accelerations = curve_accelerations(graph, x, y, options, name)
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

function Metrics.curve_jerk_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_mean"
  local values = curve_jerks(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveJerkMean = Metrics.curve_jerk_mean

function Metrics.curve_jerk_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_max"
  local values = curve_jerks(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveJerkMax = Metrics.curve_jerk_max

function Metrics.curve_jerk_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_min"
  local values = curve_jerks(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveJerkMin = Metrics.curve_jerk_min

function Metrics.curve_jerk_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_variance"
  local values = curve_jerks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/jerk_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveJerkVariance = Metrics.curve_jerk_variance

function Metrics.curve_jerk_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_std"
  local variance = Metrics.curve_jerk_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveJerkStd = Metrics.curve_jerk_std

function Metrics.curve_jerk_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_range"
  local values = curve_jerks(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/jerk_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/jerk_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveJerkRange = Metrics.curve_jerk_range

function Metrics.curve_jerk_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_energy"
  local values = curve_jerks(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/jerk_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveJerkEnergy = Metrics.curve_jerk_energy

function Metrics.curve_jerk_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_mad"
  local values = curve_jerks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/jerk_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveJerkMAD = Metrics.curve_jerk_mad

function Metrics.curve_jerk_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_cv"
  local values = curve_jerks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/jerk_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/jerk_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/jerk_metric_squared", "float32"), { 0 },
    name .. "/jerk_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/jerk_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/jerk_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/jerk_metric_epsilon", "float32"),
    name .. "/jerk_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveJerkCV = Metrics.curve_jerk_cv

function Metrics.curve_jerk_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_jerk_absolute_mean"
  local values = curve_jerks(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/jerk_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveJerkAbsoluteMean = Metrics.curve_jerk_absolute_mean

local function curve_snaps(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 5 then
    error(name .. " requires options.length >= 5", 3)
  end
  local jerks = curve_jerks(graph, x, y, options, name)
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

function Metrics.curve_snap_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_mean"
  local values = curve_snaps(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveSnapMean = Metrics.curve_snap_mean

function Metrics.curve_snap_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_max"
  local values = curve_snaps(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveSnapMax = Metrics.curve_snap_max

function Metrics.curve_snap_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_min"
  local values = curve_snaps(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveSnapMin = Metrics.curve_snap_min

function Metrics.curve_snap_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_variance"
  local values = curve_snaps(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/snap_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSnapVariance = Metrics.curve_snap_variance

function Metrics.curve_snap_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_std"
  local variance = Metrics.curve_snap_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveSnapStd = Metrics.curve_snap_std

function Metrics.curve_snap_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_range"
  local values = curve_snaps(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/snap_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/snap_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveSnapRange = Metrics.curve_snap_range

function Metrics.curve_snap_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_energy"
  local values = curve_snaps(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/snap_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveSnapEnergy = Metrics.curve_snap_energy

function Metrics.curve_snap_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_mad"
  local values = curve_snaps(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/snap_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSnapMAD = Metrics.curve_snap_mad

function Metrics.curve_snap_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_cv"
  local values = curve_snaps(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/snap_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/snap_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/snap_metric_squared", "float32"), { 0 },
    name .. "/snap_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/snap_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/snap_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/snap_metric_epsilon", "float32"),
    name .. "/snap_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveSnapCV = Metrics.curve_snap_cv

function Metrics.curve_snap_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_snap_absolute_mean"
  local values = curve_snaps(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/snap_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveSnapAbsoluteMean = Metrics.curve_snap_absolute_mean

local function curve_crackles(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 6 then
    error(name .. " requires options.length >= 6", 3)
  end
  local snaps = curve_snaps(graph, x, y, options, name)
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

function Metrics.curve_crackle_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_mean"
  local values = curve_crackles(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveCrackleMean = Metrics.curve_crackle_mean

function Metrics.curve_crackle_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_max"
  local values = curve_crackles(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveCrackleMax = Metrics.curve_crackle_max

function Metrics.curve_crackle_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_min"
  local values = curve_crackles(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveCrackleMin = Metrics.curve_crackle_min

function Metrics.curve_crackle_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_variance"
  local values = curve_crackles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/crackle_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveCrackleVariance = Metrics.curve_crackle_variance

function Metrics.curve_crackle_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_std"
  local variance = Metrics.curve_crackle_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveCrackleStd = Metrics.curve_crackle_std

function Metrics.curve_crackle_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_range"
  local values = curve_crackles(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/crackle_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/crackle_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveCrackleRange = Metrics.curve_crackle_range

function Metrics.curve_crackle_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_energy"
  local values = curve_crackles(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/crackle_metric_squared", "float32"), { 0 }, name, "float32",
    false)
end

Metrics.CurveCrackleEnergy = Metrics.curve_crackle_energy

function Metrics.curve_crackle_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_mad"
  local values = curve_crackles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_metric_difference", "float32")
  local absolute = tf.abs(graph, difference,
    name .. "/crackle_metric_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveCrackleMAD = Metrics.curve_crackle_mad

function Metrics.curve_crackle_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_cv"
  local values = curve_crackles(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/crackle_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/crackle_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/crackle_metric_squared", "float32"), { 0 },
    name .. "/crackle_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/crackle_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/crackle_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/crackle_metric_epsilon", "float32"),
    name .. "/crackle_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveCrackleCV = Metrics.curve_crackle_cv

function Metrics.curve_crackle_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_crackle_absolute_mean"
  local values = curve_crackles(graph, x, y, options, name)
  local absolute = tf.abs(graph, values,
    name .. "/crackle_metric_absolute", "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveCrackleAbsoluteMean = Metrics.curve_crackle_absolute_mean

local function curve_pops(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 7 then
    error(name .. " requires options.length >= 7", 3)
  end
  local crackles = curve_crackles(graph, x, y, options, name)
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

function Metrics.curve_pop_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_mean"
  local values = curve_pops(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurvePopMean = Metrics.curve_pop_mean

function Metrics.curve_pop_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_max"
  local values = curve_pops(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurvePopMax = Metrics.curve_pop_max

function Metrics.curve_pop_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_min"
  local values = curve_pops(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurvePopMin = Metrics.curve_pop_min

function Metrics.curve_pop_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_variance"
  local values = curve_pops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/pop_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurvePopVariance = Metrics.curve_pop_variance

function Metrics.curve_pop_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_std"
  local variance = Metrics.curve_pop_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurvePopStd = Metrics.curve_pop_std

function Metrics.curve_pop_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_range"
  local values = curve_pops(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/pop_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/pop_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurvePopRange = Metrics.curve_pop_range

function Metrics.curve_pop_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_energy"
  local values = curve_pops(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/pop_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurvePopEnergy = Metrics.curve_pop_energy

function Metrics.curve_pop_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_mad"
  local values = curve_pops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/pop_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurvePopMAD = Metrics.curve_pop_mad

function Metrics.curve_pop_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_cv"
  local values = curve_pops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/pop_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/pop_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/pop_metric_squared", "float32"), { 0 },
    name .. "/pop_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/pop_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/pop_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/pop_metric_epsilon", "float32"),
    name .. "/pop_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurvePopCV = Metrics.curve_pop_cv

function Metrics.curve_pop_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_pop_absolute_mean"
  local values = curve_pops(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/pop_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurvePopAbsoluteMean = Metrics.curve_pop_absolute_mean

local function curve_drops(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 8 then
    error(name .. " requires options.length >= 8", 3)
  end
  local pops = curve_pops(graph, x, y, options, name)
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

function Metrics.curve_drop_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_mean"
  local values = curve_drops(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveDropMean = Metrics.curve_drop_mean

function Metrics.curve_drop_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_max"
  local values = curve_drops(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveDropMax = Metrics.curve_drop_max

function Metrics.curve_drop_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_min"
  local values = curve_drops(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveDropMin = Metrics.curve_drop_min

function Metrics.curve_drop_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_variance"
  local values = curve_drops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/drop_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveDropVariance = Metrics.curve_drop_variance

function Metrics.curve_drop_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_std"
  local variance = Metrics.curve_drop_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveDropStd = Metrics.curve_drop_std

function Metrics.curve_drop_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_range"
  local values = curve_drops(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/drop_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/drop_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveDropRange = Metrics.curve_drop_range

function Metrics.curve_drop_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_energy"
  local values = curve_drops(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/drop_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveDropEnergy = Metrics.curve_drop_energy

function Metrics.curve_drop_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_mad"
  local values = curve_drops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/drop_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveDropMAD = Metrics.curve_drop_mad

function Metrics.curve_drop_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_cv"
  local values = curve_drops(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/drop_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/drop_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/drop_metric_squared", "float32"), { 0 },
    name .. "/drop_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/drop_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/drop_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/drop_metric_epsilon", "float32"),
    name .. "/drop_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveDropCV = Metrics.curve_drop_cv

function Metrics.curve_drop_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_drop_absolute_mean"
  local values = curve_drops(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/drop_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveDropAbsoluteMean = Metrics.curve_drop_absolute_mean

local function curve_locks(graph, x, y, options, name)
  local length = options.length
  if type(length) ~= "number" or length < 9 then
    error(name .. " requires options.length >= 9", 3)
  end
  local drops = curve_drops(graph, x, y, options, name)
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

function Metrics.curve_lock_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_mean"
  local values = curve_locks(graph, x, y, options, name)
  return tf.reduce_mean(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveLockMean = Metrics.curve_lock_mean

function Metrics.curve_lock_max(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_max"
  local values = curve_locks(graph, x, y, options, name)
  return tf.reduce_max(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveLockMax = Metrics.curve_lock_max

function Metrics.curve_lock_min(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_min"
  local values = curve_locks(graph, x, y, options, name)
  return tf.reduce_min(graph, values, { 0 }, name, "float32", false)
end

Metrics.CurveLockMin = Metrics.curve_lock_min

function Metrics.curve_lock_variance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_variance"
  local values = curve_locks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_stat_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_stat_difference", "float32")
  return tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/lock_stat_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveLockVariance = Metrics.curve_lock_variance

function Metrics.curve_lock_std(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_std"
  local variance = Metrics.curve_lock_variance(graph, x, y,
    { length = options.length, name = name .. "/variance" })
  return tf.sqrt(graph, variance, name, "float32")
end

Metrics.CurveLockStd = Metrics.curve_lock_std

function Metrics.curve_lock_range(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_range"
  local values = curve_locks(graph, x, y, options, name)
  local maximum = tf.reduce_max(graph, values, { 0 },
    name .. "/lock_metric_maximum", "float32", false)
  local minimum = tf.reduce_min(graph, values, { 0 },
    name .. "/lock_metric_minimum", "float32", false)
  return tf.sub(graph, maximum, minimum, name, "float32")
end

Metrics.CurveLockRange = Metrics.curve_lock_range

function Metrics.curve_lock_energy(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_energy"
  local values = curve_locks(graph, x, y, options, name)
  return tf.reduce_mean(graph, tf.square(graph, values,
    name .. "/lock_metric_squared", "float32"), { 0 }, name, "float32", false)
end

Metrics.CurveLockEnergy = Metrics.curve_lock_energy

function Metrics.curve_lock_mad(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_mad"
  local values = curve_locks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_metric_difference", "float32")
  local absolute = tf.abs(graph, difference, name .. "/lock_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveLockMAD = Metrics.curve_lock_mad

function Metrics.curve_lock_cv(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_cv"
  local values = curve_locks(graph, x, y, options, name)
  local mean = tf.reduce_mean(graph, values, { 0 },
    name .. "/lock_metric_mean", "float32", false)
  local difference = tf.sub(graph, values, mean,
    name .. "/lock_metric_difference", "float32")
  local variance = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/lock_metric_squared", "float32"), { 0 },
    name .. "/lock_metric_variance", "float32", false)
  local standard_deviation = tf.sqrt(graph, variance,
    name .. "/lock_metric_std", "float32")
  local denominator = tf.add(graph, tf.abs(graph, mean,
    name .. "/lock_metric_absolute_mean", "float32"), tf.constant(graph,
    1e-12, name .. "/lock_metric_epsilon", "float32"),
    name .. "/lock_metric_denominator", "float32")
  return tf.div(graph, standard_deviation, denominator, name, "float32")
end

Metrics.CurveLockCV = Metrics.curve_lock_cv

function Metrics.curve_lock_absolute_mean(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_lock_absolute_mean"
  local values = curve_locks(graph, x, y, options, name)
  local absolute = tf.abs(graph, values, name .. "/lock_metric_absolute",
    "float32")
  return tf.reduce_mean(graph, absolute, { 0 }, name, "float32", false)
end

Metrics.CurveLockAbsoluteMean = Metrics.curve_lock_absolute_mean

function Metrics.curve_absolute_area(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_absolute_area"
  local signed = Metrics.curve_signed_area(graph, x, y,
    { length = options.length, name = name .. "/signed_area" })
  return tf.abs(graph, signed, name, "float32")
end

Metrics.CurveAbsoluteArea = Metrics.curve_absolute_area

function Metrics.curve_bbox_fill_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_fill_ratio"
  local area = Metrics.curve_absolute_area(graph, x, y,
    { length = options.length, name = name .. "/absolute_area" })
  local bbox = Metrics.curve_bbox_area(graph, x, y,
    { length = options.length, name = name .. "/bbox_area" })
  bbox = tf.maximum(graph, bbox, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_bbox", "float32")
  return tf.div(graph, area, bbox, name, "float32")
end

Metrics.CurveBBoxFillRatio = Metrics.curve_bbox_fill_ratio

function Metrics.curve_chord_diagonal_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_chord_diagonal_ratio"
  local chord = Metrics.curve_chord_length(graph, x, y,
    { length = options.length, name = name .. "/chord_length" })
  local diagonal = Metrics.curve_bbox_diagonal(graph, x, y,
    { length = options.length, name = name .. "/bbox_diagonal" })
  diagonal = tf.maximum(graph, diagonal, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_diagonal", "float32")
  return tf.div(graph, chord, diagonal, name, "float32")
end

Metrics.CurveChordDiagonalRatio = Metrics.curve_chord_diagonal_ratio

function Metrics.curve_length_perimeter_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_length_perimeter_ratio"
  local length = Metrics.curve_length(graph, x, y,
    { length = options.length, name = name .. "/curve_length" })
  local perimeter = Metrics.curve_bbox_perimeter(graph, x, y,
    { length = options.length, name = name .. "/bbox_perimeter" })
  perimeter = tf.maximum(graph, perimeter, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_perimeter", "float32")
  return tf.div(graph, length, perimeter, name, "float32")
end

Metrics.CurveLengthPerimeterRatio = Metrics.curve_length_perimeter_ratio

function Metrics.curve_length_diagonal_ratio(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_length_diagonal_ratio"
  local length = Metrics.curve_length(graph, x, y,
    { length = options.length, name = name .. "/curve_length" })
  local diagonal = Metrics.curve_bbox_diagonal(graph, x, y,
    { length = options.length, name = name .. "/bbox_diagonal" })
  diagonal = tf.maximum(graph, diagonal, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_diagonal", "float32")
  return tf.div(graph, length, diagonal, name, "float32")
end

Metrics.CurveLengthDiagonalRatio = Metrics.curve_length_diagonal_ratio

local function curve_bbox_bounds_values(graph, x, y, options, name)
  local _, _, _, _, x_values, y_values = curve_polygon_values(graph, x, y,
    options, name)
  local x_minimum = tf.reduce_min(graph, x_values, { 0 },
    name .. "/x_minimum", "float32", false)
  local x_maximum = tf.reduce_max(graph, x_values, { 0 },
    name .. "/x_maximum", "float32", false)
  local y_minimum = tf.reduce_min(graph, y_values, { 0 },
    name .. "/y_minimum", "float32", false)
  local y_maximum = tf.reduce_max(graph, y_values, { 0 },
    name .. "/y_maximum", "float32", false)
  return x_minimum, x_maximum, y_minimum, y_maximum
end

function Metrics.curve_bbox_center_x(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_center_x"
  local x_minimum, x_maximum = curve_bbox_bounds_values(graph, x, y, options,
    name)
  local total = tf.add(graph, x_minimum, x_maximum, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.CurveBBoxCenterX = Metrics.curve_bbox_center_x

function Metrics.curve_bbox_center_y(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_center_y"
  local _, _, y_minimum, y_maximum = curve_bbox_bounds_values(graph, x, y,
    options, name)
  local total = tf.add(graph, y_minimum, y_maximum, name .. "/sum", "float32")
  return tf.mul(graph, total, tf.constant(graph, 0.5, name .. "/half",
    "float32"), name, "float32")
end

Metrics.CurveBBoxCenterY = Metrics.curve_bbox_center_y

function Metrics.curve_bbox_center_norm(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_center_norm"
  local center_x = Metrics.curve_bbox_center_x(graph, x, y,
    { length = options.length, name = name .. "/center_x" })
  local center_y = Metrics.curve_bbox_center_y(graph, x, y,
    { length = options.length, name = name .. "/center_y" })
  local squared = tf.add(graph, tf.square(graph, center_x,
    name .. "/x_squared", "float32"), tf.square(graph, center_y,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.sqrt(graph, squared, name, "float32")
end

Metrics.CurveBBoxCenterNorm = Metrics.curve_bbox_center_norm

function Metrics.curve_centroid_bbox_center_distance(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_centroid_bbox_center_distance"
  local centroid_x = Metrics.curve_centroid_x(graph, x, y,
    { length = options.length, name = name .. "/centroid_x" })
  local centroid_y = Metrics.curve_centroid_y(graph, x, y,
    { length = options.length, name = name .. "/centroid_y" })
  local center_x = Metrics.curve_bbox_center_x(graph, x, y,
    { length = options.length, name = name .. "/center_x" })
  local center_y = Metrics.curve_bbox_center_y(graph, x, y,
    { length = options.length, name = name .. "/center_y" })
  local x_difference = tf.sub(graph, centroid_x, center_x,
    name .. "/x_difference", "float32")
  local y_difference = tf.sub(graph, centroid_y, center_y,
    name .. "/y_difference", "float32")
  local squared = tf.add(graph, tf.square(graph, x_difference,
    name .. "/x_squared", "float32"), tf.square(graph, y_difference,
    name .. "/y_squared", "float32"), name .. "/squared_sum", "float32")
  return tf.sqrt(graph, squared, name, "float32")
end

Metrics.CurveCentroidBBoxCenterDistance =
  Metrics.curve_centroid_bbox_center_distance

function Metrics.curve_bbox_eccentricity(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_bbox_eccentricity"
  local x_minimum, x_maximum, y_minimum, y_maximum =
    curve_bbox_bounds_values(graph, x, y, options, name)
  local x_extent = tf.sub(graph, x_maximum, x_minimum,
    name .. "/x_extent", "float32")
  local y_extent = tf.sub(graph, y_maximum, y_minimum,
    name .. "/y_extent", "float32")
  local maximum = tf.maximum(graph, x_extent, y_extent, name .. "/maximum",
    "float32")
  local minimum = tf.minimum(graph, x_extent, y_extent, name .. "/minimum",
    "float32")
  maximum = tf.maximum(graph, maximum, tf.constant(graph, 1e-12,
    name .. "/epsilon", "float32"), name .. "/safe_maximum", "float32")
  local ratio = tf.div(graph, minimum, maximum, name .. "/ratio", "float32")
  local complement = tf.sub(graph, tf.constant(graph, 1, name .. "/one",
    "float32"), tf.square(graph, ratio, name .. "/ratio_squared", "float32"),
    name .. "/complement", "float32")
  complement = tf.maximum(graph, complement, tf.constant(graph, 0,
    name .. "/zero", "float32"), name .. "/safe_complement", "float32")
  return tf.sqrt(graph, complement, name, "float32")
end

Metrics.CurveBBoxEccentricity = Metrics.curve_bbox_eccentricity

local function curve_skewness_metric(graph, values, name)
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
  return tf.div(graph, third_moment, denominator, name, "float32")
end

local function curve_kurtosis_metric(graph, values, name)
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
    "float32"), name, "float32")
end

function Metrics.curve_slope_skewness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_skewness"
  local values = curve_slope_values(graph, x, y, options, name)
  return curve_skewness_metric(graph, values, name)
end

Metrics.CurveSlopeSkewness = Metrics.curve_slope_skewness

function Metrics.curve_slope_kurtosis(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_slope_kurtosis"
  local values = curve_slope_values(graph, x, y, options, name)
  return curve_kurtosis_metric(graph, values, name)
end

Metrics.CurveSlopeKurtosis = Metrics.curve_slope_kurtosis

function Metrics.curve_speed_skewness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_skewness"
  local values = curve_speeds(graph, x, y, options, name)
  return curve_skewness_metric(graph, values, name)
end

Metrics.CurveSpeedSkewness = Metrics.curve_speed_skewness

function Metrics.curve_speed_kurtosis(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_speed_kurtosis"
  local values = curve_speeds(graph, x, y, options, name)
  return curve_kurtosis_metric(graph, values, name)
end

Metrics.CurveSpeedKurtosis = Metrics.curve_speed_kurtosis

function Metrics.curve_curvature_skewness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_skewness"
  local values = curve_curvature_values(graph, x, y, options, name)
  return curve_skewness_metric(graph, values, name)
end

Metrics.CurveCurvatureSkewness = Metrics.curve_curvature_skewness

function Metrics.curve_curvature_kurtosis(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_curvature_kurtosis"
  local values = curve_curvature_values(graph, x, y, options, name)
  return curve_kurtosis_metric(graph, values, name)
end

Metrics.CurveCurvatureKurtosis = Metrics.curve_curvature_kurtosis

function Metrics.curve_segment_length_skewness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_skewness"
  local values = curve_segment_lengths(graph, x, y, options, name)
  return curve_skewness_metric(graph, values, name)
end

Metrics.CurveSegmentLengthSkewness = Metrics.curve_segment_length_skewness

function Metrics.curve_segment_length_kurtosis(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_segment_length_kurtosis"
  local values = curve_segment_lengths(graph, x, y, options, name)
  return curve_kurtosis_metric(graph, values, name)
end

Metrics.CurveSegmentLengthKurtosis = Metrics.curve_segment_length_kurtosis

function Metrics.curve_turning_angle_skewness(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_skewness"
  local values = curve_turning_angles(graph, x, y, options, name)
  return curve_skewness_metric(graph, values, name)
end

Metrics.CurveTurningAngleSkewness = Metrics.curve_turning_angle_skewness

function Metrics.curve_turning_angle_kurtosis(graph, x, y, options)
  options = options or {}
  local name = options.name or "curve_turning_angle_kurtosis"
  local values = curve_turning_angles(graph, x, y, options, name)
  return curve_kurtosis_metric(graph, values, name)
end

Metrics.CurveTurningAngleKurtosis = Metrics.curve_turning_angle_kurtosis

return Metrics
