local tf = require("tensorflow")

local Constraints = {}

local function axes(value)
  if type(value) == "number" then return { value } end
  return value or { 0 }
end

local function row_norm(graph, input, axis, name, dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local total = tf.reduce_sum(graph, squared, axis, name .. "/sum", dtype,
    true)
  return tf.sqrt(graph, tf.maximum(graph, total, tf.constant(graph, 1e-12,
    name .. "/norm_epsilon", dtype), name .. "/safe_sum", dtype),
    name .. "/norm", dtype)
end

local function validate_bound(value, label)
  if type(value) ~= "number" or value ~= value or value < 0 or
      value == math.huge then
    error(label .. " must be finite and non-negative", 3)
  end
  return value
end

function Constraints.max_norm(graph, input, max_value, options)
  options = options or {}
  local name = options.name or "max_norm"
  local dtype = options.dtype or input.dtype or "float32"
  max_value = validate_bound(max_value or 2, name .. " max_value")
  local norm = row_norm(graph, input, axes(options.axis), name, dtype)
  local maximum = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  local factor = tf.minimum(graph, tf.constant(graph, 1, name .. "/one",
    dtype), tf.div(graph, tf.constant(graph, max_value, name .. "/maximum",
    dtype), maximum, name .. "/ratio", dtype), name .. "/factor", dtype)
  return tf.mul(graph, input, factor, name .. "/output", dtype)
end

function Constraints.unit_norm(graph, input, options)
  options = options or {}
  local name = options.name or "unit_norm"
  local dtype = options.dtype or input.dtype or "float32"
  local norm = row_norm(graph, input, axes(options.axis), name, dtype)
  norm = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  return tf.div(graph, input, norm, name .. "/output", dtype)
end

function Constraints.non_neg(graph, input, options)
  options = options or {}
  local name = options.name or "non_neg"
  local dtype = options.dtype or input.dtype or "float32"
  return tf.maximum(graph, input, tf.constant(graph, 0, name .. "/zero",
    dtype), name .. "/output", dtype)
end

function Constraints.min_max_norm(graph, input, min_value, max_value, options)
  options = options or {}
  local name = options.name or "min_max_norm"
  local dtype = options.dtype or input.dtype or "float32"
  min_value = validate_bound(min_value or 0, name .. " min_value")
  max_value = validate_bound(max_value or 1, name .. " max_value")
  if min_value > max_value then
    error(name .. " min_value must not exceed max_value", 3)
  end
  local norm = row_norm(graph, input, axes(options.axis), name, dtype)
  norm = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  local lower = tf.div(graph, tf.constant(graph, min_value,
    name .. "/minimum", dtype), norm, name .. "/lower_ratio", dtype)
  local upper = tf.div(graph, tf.constant(graph, max_value,
    name .. "/maximum_value", dtype), norm, name .. "/upper_ratio", dtype)
  local bounded = tf.minimum(graph, tf.maximum(graph,
    tf.constant(graph, 1, name .. "/one", dtype), lower,
    name .. "/at_least_min", dtype), upper, name .. "/bounded_ratio", dtype)
  return tf.mul(graph, input, bounded, name .. "/output", dtype)
end

function Constraints.radial(graph, input, options)
  options = options or {}
  local name = options.name or "radial"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  local norm = row_norm(graph, input, { 1 }, name, dtype)
  norm = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  return tf.div(graph, input, norm, name .. "/output", dtype)
end

function Constraints.min_norm(graph, input, min_value, options)
  options = options or {}
  local name = options.name or "min_norm"
  local dtype = options.dtype or input.dtype or "float32"
  min_value = validate_bound(min_value or 1, name .. " min_value")
  local norm = row_norm(graph, input, axes(options.axis), name, dtype)
  norm = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  local factor = tf.maximum(graph, tf.constant(graph, 1, name .. "/one",
    dtype), tf.div(graph, tf.constant(graph, min_value, name .. "/minimum",
    dtype), norm, name .. "/ratio", dtype), name .. "/factor", dtype)
  return tf.mul(graph, input, factor, name .. "/output", dtype)
end

function Constraints.max_abs(graph, input, max_value, options)
  options = options or {}
  local name = options.name or "max_abs"
  local dtype = options.dtype or input.dtype or "float32"
  max_value = validate_bound(max_value or 1, name .. " max_value")
  local bound = tf.constant(graph, max_value, name .. "/maximum", dtype)
  local negative = tf.mul(graph, bound, tf.constant(graph, -1,
    name .. "/negative_one", dtype), name .. "/negative_bound", dtype)
  local clipped = tf.maximum(graph, input, negative, name .. "/clipped_low",
    dtype)
  return tf.minimum(graph, clipped, bound, name .. "/output", dtype)
end

function Constraints.non_pos(graph, input, options)
  options = options or {}
  local name = options.name or "non_pos"
  local dtype = options.dtype or input.dtype or "float32"
  return tf.minimum(graph, input, tf.constant(graph, 0, name .. "/zero",
    dtype), name .. "/output", dtype)
end

function Constraints.clip(graph, input, minimum, maximum, options)
  options = options or {}
  local name = options.name or "clip"
  local dtype = options.dtype or input.dtype or "float32"
  if type(minimum) ~= "number" or type(maximum) ~= "number" or
      minimum > maximum then
    error(name .. " requires numeric bounds with minimum <= maximum", 3)
  end
  return tf.clip_by_value(graph, input, minimum, maximum, name .. "/output",
    dtype)
end

function Constraints.project_l2_ball(graph, input, radius, options)
  options = options or {}
  local name = options.name or "project_l2_ball"
  local dtype = options.dtype or input.dtype or "float32"
  radius = validate_bound(radius or 1, name .. " radius")
  local norm = row_norm(graph, input, axes(options.axis), name, dtype)
  norm = tf.maximum(graph, norm, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  local factor = tf.minimum(graph, tf.constant(graph, 1, name .. "/one",
    dtype), tf.div(graph, tf.constant(graph, radius, name .. "/radius", dtype),
    norm, name .. "/ratio", dtype), name .. "/factor", dtype)
  return tf.mul(graph, input, factor, name .. "/output", dtype)
end

return Constraints
