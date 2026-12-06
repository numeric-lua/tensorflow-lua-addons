local tf = require("tensorflow")
local Ops = require("tensorflow_addons.ops")
local Image = require("tensorflow_addons.image")
local Text = require("tensorflow_addons.text")

local Layers = {}

local function ones(count)
  local values = {}
  for index = 1, count do values[index] = 1 end
  return values
end

local function zeros(count)
  local values = {}
  for index = 1, count do values[index] = 0 end
  return values
end

local function filled(shape, value, depth)
  depth = depth or 1
  if depth > #shape then return value end
  local result = {}
  for index = 1, shape[depth] do
    result[index] = filled(shape, value, depth + 1)
  end
  return result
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

local function last_dimension(graph, tensor, name, dtype)
  local shape = tf.shape(graph, tensor, name .. "/shape", dtype)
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
  return tf.reshape(graph, desc:finish(), {}, name .. "/scalar", "int32")
end

local function shape_prefix(graph, shape, name)
  local begin = tf.constant(graph, { 0 }, name .. "/begin", "int32")
  local limit = tf.constant(graph, { -1 }, name .. "/end", "int32")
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
  return desc:finish()
end

local function floor_div_int32(graph, a, b, name)
  local desc = graph:new_operation("FloorDiv", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", "int32")
  return desc:finish()
end

local function reshape_dynamic(graph, input, shape, name, dtype)
  local desc = graph:new_operation("Reshape", name)
  desc:add_input(input)
  desc:add_input(shape)
  desc:set_type("T", dtype)
  desc:set_type("Tshape", "int32")
  return desc:finish()
end

local function maxout_last(graph, input, num_units, name, dtype)
  local shape = tf.shape(graph, input, name .. "/shape", dtype)
  local channels = last_dimension(graph, input, name .. "/channels", dtype)
  local units = tf.constant(graph, num_units, name .. "/units", "int32")
  local per_group = floor_div_int32(graph, channels, units,
    name .. "/per_group")
  local tail = pack_int32(graph, { units, per_group },
    name .. "/tail_shape")
  local grouped_shape = tf.concat(graph, {
    shape_prefix(graph, shape, name .. "/prefix"),
    tail,
  }, 0, name .. "/grouped_shape", "int32")
  local grouped = reshape_dynamic(graph, input, grouped_shape,
    name .. "/grouped", dtype)
  return tf.reduce_max(graph, grouped, { -1 }, name .. "/output", dtype, false)
end

local function normalize(graph, input, axes, name, dtype, options)
  local epsilon = options.epsilon or 1e-5
  local mean = tf.reduce_mean(graph, input, axes, name .. "/mean", dtype, true)
  local centered = tf.sub(graph, input, mean, name .. "/centered", dtype)
  local variance = tf.reduce_mean(graph, tf.square(graph, centered,
    name .. "/squared", dtype), axes, name .. "/variance", dtype, true)
  local epsilon_op = tf.constant(graph, epsilon, name .. "/epsilon", dtype)
  local safe_variance = Ops.maximum(graph, variance, epsilon_op,
    name .. "/safe_variance", dtype)
  local denominator = tf.sqrt(graph, tf.add(graph, safe_variance, epsilon_op,
    name .. "/denominator_base", dtype), name .. "/denominator", dtype)
  return tf.div(graph, centered, denominator, name .. "/normalized", dtype)
end

local function affine(graph, normalized, channels, name, dtype)
  local gamma = tf.variable(graph, ones(channels), name .. "/gamma",
    { dtype = dtype })
  local beta = tf.variable(graph, zeros(channels), name .. "/beta",
    { dtype = dtype })
  local scaled = tf.mul(graph, normalized, gamma.read, name .. "/scaled",
    dtype)
  local output = tf.add(graph, scaled, beta.read, name .. "/output", dtype)
  return output, gamma, beta
end

function Layers.group_normalization(graph, input, groups, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" then
    error("group_normalization requires options.input_shape", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "group_normalization"
  local channels = shape[#shape]
  if channels % groups ~= 0 then error("groups must divide channels", 3) end
  local grouped, axes, restore
  if #shape == 1 then
    grouped = tf.reshape(graph, input, { -1, groups, channels / groups },
      prefix .. "/grouped", dtype)
    axes = { 0, 2 }
    restore = { -1, channels }
  elseif #shape == 3 then
    grouped = tf.reshape(graph, input,
      { -1, shape[1], shape[2], groups, channels / groups },
      prefix .. "/grouped", dtype)
    axes = { 1, 2, 4 }
    restore = { -1, shape[1], shape[2], channels }
  else
    error("group_normalization supports rank-2 or NHWC rank-4 inputs", 3)
  end
  local normalized = normalize(graph, grouped, axes, prefix, dtype, options)
  normalized = tf.reshape(graph, normalized, restore, prefix .. "/ungrouped",
    dtype)
  local output, gamma, beta = affine(graph, normalized, channels, prefix, dtype)
  return {
    output = output, gamma = gamma, beta = beta, variables = { gamma, beta },
    initializers = { gamma.initializer, beta.initializer }, channels = channels,
  }
end

function Layers.instance_normalization(graph, input, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" then
    error("instance_normalization requires options.input_shape", 3)
  end
  local channels = shape[#shape]
  return Layers.group_normalization(graph, input, channels,
    { input_shape = shape, epsilon = options.epsilon,
      dtype = options.dtype, name = options.name or "instance_normalization" })
end

-- Poisson layer.  Sampling is deterministic unless the caller supplies
-- options.noise; with noise it applies the standard inverse-CDF transform.
function Layers.poisson(graph, log_rate, options)
  options = options or {}
  local name = options.name or "poisson"
  local dtype = options.dtype or "float32"
  local rate = tf.exp(graph, log_rate, name .. "/rate", dtype)
  if options.noise == nil then return rate end
  local transformed = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    options.noise, name .. "/complement", dtype)
  return tf.mul(graph, tf.constant(graph, -1, name .. "/negative", dtype),
    tf.log(graph, tf.maximum(graph, transformed,
      tf.constant(graph, 1e-7, name .. "/epsilon", dtype), name .. "/safe",
      dtype), name .. "/log", dtype), name, dtype)
end

function Layers.quantization(graph, input, options)
  options = options or {}
  local name = options.name or "quantization"
  local dtype = options.dtype or "float32"
  local min_value = options.min_value or -6
  local max_value = options.max_value or 6
  local desc = graph:new_operation("FakeQuantWithMinMaxVars", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, min_value, name .. "/min", dtype))
  desc:add_input(tf.constant(graph, max_value, name .. "/max", dtype))
  desc:set_int("num_bits", options.num_bits or 8)
  desc:set_bool("narrow_range", options.narrow_range == true)
  return desc:finish()
end

function Layers.layer_normalization(graph, input, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" then
    error("layer_normalization requires options.input_shape", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "layer_normalization"
  local channels = shape[#shape]
  local normalized = normalize(graph, input, { #shape - 1 }, prefix, dtype,
    options)
  local output, gamma, beta = affine(graph, normalized, channels, prefix, dtype)
  return {
    output = output, gamma = gamma, beta = beta, variables = { gamma, beta },
    initializers = { gamma.initializer, beta.initializer }, channels = channels,
  }
end

function Layers.weight_normalization(graph, shape, options)
  options = options or {}
  if type(shape) ~= "table" or #shape < 1 then
    error("weight_normalization requires a weight shape", 3)
  end
  local dtype = options.dtype or "float32"
  local prefix = options.name or "weight_normalization"
  local bound = math.sqrt(6 / (shape[1] * (shape[#shape] or 1)))
  local function random_tensor(dimension)
    if dimension > #shape then return (math.random() * 2 - 1) * bound end
    local result = {}
    for index = 1, shape[dimension] do
      result[index] = random_tensor(dimension + 1)
    end
    return result
  end
  local v = tf.variable(graph, random_tensor(1), prefix .. "/v",
    { dtype = dtype })
  local g_values = {}
  for index = 1, shape[#shape] do g_values[index] = 1 end
  local g = tf.variable(graph, g_values, prefix .. "/g", { dtype = dtype })
  local flat = tf.reshape(graph, v.read, { -1, shape[#shape] },
    prefix .. "/flat", dtype)
  local squared = tf.square(graph, flat, prefix .. "/squared", dtype)
  local variance = tf.reduce_sum(graph, squared, { 0 }, prefix .. "/norm",
    dtype, true)
  local denominator = tf.sqrt(graph, tf.add(graph, variance,
    tf.constant(graph, options.epsilon or 1e-12, prefix .. "/epsilon", dtype),
    prefix .. "/denominator_base", dtype), prefix .. "/denominator", dtype)
  local normalized = tf.div(graph, flat, denominator, prefix .. "/normalized",
    dtype)
  local scaled = tf.mul(graph, normalized, g.read, prefix .. "/scaled", dtype)
  local output = tf.reshape(graph, scaled, shape, prefix .. "/weight", dtype)
  return {
    output = output, v = v, g = g, variables = { v, g },
    initializers = { v.initializer, g.initializer }, shape = shape,
  }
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

local function assign(graph, ref, value, name, dtype)
local desc = graph:new_operation("Assign", name)
desc:add_input(ref)
desc:add_input(value)
desc:set_type("T", dtype)
desc:set_bool("use_locking", true)
return desc:finish()
end

local function l2_normalize(graph, value, name, dtype, epsilon)
local squared = tf.square(graph, value, name .. "/squared", dtype)
local total = tf.reduce_sum(graph, squared, { 0, 1 }, name .. "/sum", dtype)
local norm = tf.sqrt(graph, tf.add(graph, total,
  tf.constant(graph, epsilon or 1e-12, name .. "/epsilon", dtype),
  name .. "/norm_base", dtype), name .. "/norm", dtype)
return tf.div(graph, value, norm, name .. "/normalized", dtype)
end

function Layers.spectral_normalization(graph, weight, options)
options = options or {}
local shape = options.weight_shape
if type(shape) ~= "table" or #shape ~= 2 then
  error("spectral_normalization requires options.weight_shape = {m, n}", 3)
end
local m, n = shape[1], shape[2]
local dtype = options.dtype or "float32"
local prefix = options.name or "spectral_normalization"
local iterations = options.iterations or 1
if type(iterations) ~= "number" or iterations < 0 then
  error("spectral_normalization iterations must be non-negative", 3)
end
local function initial_vector(count)
  local value = 1 / math.sqrt(count)
  local result = {}
  for index = 1, count do result[index] = { value } end
  return result
end
local u = tf.variable(graph, initial_vector(m), prefix .. "/u",
  { dtype = dtype })
local v = tf.variable(graph, initial_vector(n), prefix .. "/v",
  { dtype = dtype })
local u_value, v_value = u.read, v.read
for iteration = 1, iterations do
  local wt_u = matmul(graph, weight, u_value, true, false,
    prefix .. "/wt_u_" .. iteration, dtype)
  v_value = l2_normalize(graph, wt_u, prefix .. "/v_" .. iteration, dtype,
    options.epsilon)
  local w_v = matmul(graph, weight, v_value, false, false,
    prefix .. "/w_v_" .. iteration, dtype)
  u_value = l2_normalize(graph, w_v, prefix .. "/u_" .. iteration, dtype,
    options.epsilon)
end
local wv = matmul(graph, weight, v_value, false, false,
  prefix .. "/final_wv", dtype)
local sigma = tf.reduce_sum(graph, tf.mul(graph, u_value, wv,
  prefix .. "/sigma_tensor", dtype), { 0, 1 }, prefix .. "/sigma", dtype)
local safe_sigma = Ops.maximum(graph, sigma,
  tf.constant(graph, options.epsilon or 1e-12, prefix .. "/sigma_epsilon",
    dtype), prefix .. "/safe_sigma", dtype)
local output = tf.div(graph, weight, safe_sigma, prefix .. "/weight", dtype)
local updates = {
  assign(graph, u.ref, u_value, prefix .. "/update_u", dtype),
  assign(graph, v.ref, v_value, prefix .. "/update_v", dtype),
}
return {
  output = output, u = u, v = v, variables = { u, v },
  initializers = { u.initializer, v.initializer }, updates = updates,
  sigma = sigma, weight_shape = shape,
}
end

-- Maxout layer.  The selected axis is moved to the end, its channels are
-- grouped into num_units groups, and the maximum of each group is returned.
function Layers.maxout(graph, input, num_units, options)
  options = options or {}
  local name = options.name or "maxout"
  local dtype = options.dtype or input.dtype or "float32"
  if type(num_units) ~= "number" or num_units % 1 ~= 0 or num_units < 1 then
    error("maxout requires num_units to be a positive integer", 3)
  end
  local axis = options.axis or -1
  local shape = options.input_shape
  local rank = type(shape) == "table" and #shape or nil
  local inverse
  if axis ~= -1 and rank == nil then
    error("maxout requires options.input_shape when axis is not -1", 3)
  end
  if rank ~= nil then
    if type(axis) ~= "number" or axis % 1 ~= 0 then
      error("maxout axis must be an integer", 3)
    end
    if axis < 0 then axis = axis + rank end
    if axis < 0 or axis >= rank then
      error("maxout axis is out of range", 3)
    end
    local channels = shape[axis + 1]
    if channels % num_units ~= 0 then
      error("maxout num_units must divide the selected axis size", 3)
    end
    if axis ~= rank - 1 then
      local perm = {}
      inverse = {}
      for index = 0, rank - 1 do
        if index ~= axis then perm[#perm + 1] = index end
      end
      perm[#perm + 1] = axis
      for index = 1, rank do inverse[perm[index] + 1] = index - 1 end
      input = tf.transpose(graph, input, perm, name .. "/transpose", dtype)
    end
  end
  local output = maxout_last(graph, input, num_units, name, dtype)
  if inverse ~= nil then
    output = tf.transpose(graph, output, inverse, name .. "/untranspose", dtype)
  end
  return output
end

Layers.Maxout = Layers.maxout

local function random_uniform_scalar(graph, name, dtype, seed, seed2)
  local shape = tf.constant(graph, {}, name .. "/shape", "int32")
  local desc = graph:new_operation("RandomUniform", name)
  desc:add_input(shape)
  desc:set_type("dtype", dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", seed2 or 0)
  return desc:finish()
end

local function less_scalar(graph, value, threshold, name, dtype)
  local desc = graph:new_operation("Less", name)
  desc:add_input(value)
  desc:add_input(threshold)
  desc:set_type("T", dtype)
  return desc:finish()
end

-- Stochastic depth, matching tfa.layers.StochasticDepth's [shortcut, residual]
-- semantics.  Training keeps the whole residual branch with probability
-- survival_probability; inference scales the residual by that probability.
function Layers.stochastic_depth(graph, shortcut, residual, options)
  options = options or {}
  local name = options.name or "stochastic_depth"
  local dtype = options.dtype or shortcut.dtype or "float32"
  local probability = options.survival_probability
  if probability == nil then probability = 0.5 end
  if type(probability) ~= "number" or probability ~= probability or
      probability < 0 or probability > 1 then
    error("stochastic_depth survival_probability must be in [0, 1]", 3)
  end
  local shortcut_value = tf.cast(graph, shortcut,
    shortcut.dtype or dtype, dtype, name .. "/shortcut")
  local residual_value = tf.cast(graph, residual,
    residual.dtype or dtype, dtype, name .. "/residual")
  local probability_op = tf.constant(graph, probability,
    name .. "/survival_probability", dtype)
  local scaled_residual = tf.mul(graph, probability_op, residual_value,
    name .. "/scaled_residual", dtype)
  local inference = tf.add(graph, shortcut_value, scaled_residual,
    name .. "/inference", dtype)
  local training = options.training
  if training == false then return inference end
  local random = random_uniform_scalar(graph, name .. "/random", dtype,
    options.seed, options.seed2)
  local mask = less_scalar(graph, random, probability_op, name .. "/mask",
    dtype)
  local mask_value = tf.cast(graph, mask, "bool", dtype, name .. "/mask_value")
  local residual_branch = tf.mul(graph, mask_value, residual_value,
    name .. "/residual_branch", dtype)
  local train_output = tf.add(graph, shortcut_value, residual_branch,
    name .. "/training", dtype)
  if type(training) == "table" and training.oper ~= nil then
    return tf.where(graph, training, train_output, inference, name, dtype)
  end
  return train_output
end

Layers.StochasticDepth = Layers.stochastic_depth

-- Filter response normalization, matching tfa.layers.FilterResponseNormalization.
-- The layer normalizes each channel over the spatial axes [1, 2] of an NHWC
-- tensor and applies per-channel scale and offset.  options.learned_epsilon
-- adds the trainable positive epsilon term from TensorFlow Addons.
function Layers.filter_response_normalization(graph, input, options)
  options = options or {}
  local shape = options.input_shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error("filter_response_normalization requires a rank-4 input_shape", 3)
  end
  local dtype = options.dtype or input.dtype or "float32"
  local prefix = options.name or "filter_response_normalization"
  local axis = options.axis or { 1, 2 }
  if type(axis) ~= "table" or #axis ~= 2 then
    error("filter_response_normalization axis must be { 1, 2 }", 3)
  end
  local resolved = {}
  for index = 1, #axis do
    local value = axis[index]
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("filter_response_normalization axis entries must be integers", 3)
    end
    if value < 0 then value = value + #shape end
    resolved[index] = value
  end
  if resolved[1] ~= 1 or resolved[2] ~= 2 then
    error("filter_response_normalization operates on spatial axes { 1, 2 }", 3)
  end
  local epsilon = options.epsilon
  if epsilon == nil then epsilon = 1e-6 end
  if type(epsilon) ~= "number" or epsilon ~= epsilon or
      epsilon == math.huge or epsilon == -math.huge then
    error("filter_response_normalization epsilon must be a finite number", 3)
  end
  local channels = shape[4]
  local gamma = tf.variable(graph, filled({ 1, 1, 1, channels }, 1),
    prefix .. "/gamma", { dtype = dtype })
  local beta = tf.variable(graph, filled({ 1, 1, 1, channels }, 0),
    prefix .. "/beta", { dtype = dtype })
  local variables = { gamma, beta }
  local initializers = { gamma.initializer, beta.initializer }
  local squared = tf.square(graph, input, prefix .. "/squared", dtype)
  local nu2 = tf.reduce_mean(graph, squared, { 1, 2 }, prefix .. "/nu2", dtype,
    true)
  local epsilon_op = tf.constant(graph, math.abs(epsilon),
    prefix .. "/epsilon", dtype)
  local epsilon_total = epsilon_op
  local learned_epsilon
  if options.learned_epsilon == true then
    learned_epsilon = tf.variable(graph, { 1e-4 },
      prefix .. "/learned_epsilon", { dtype = dtype })
    local absolute = tf.abs(graph, learned_epsilon.read,
      prefix .. "/learned_epsilon_abs", dtype)
    epsilon_total = tf.add(graph, epsilon_op, absolute,
      prefix .. "/epsilon_total", dtype)
    variables[#variables + 1] = learned_epsilon
    initializers[#initializers + 1] = learned_epsilon.initializer
  end
  local denominator_base = tf.add(graph, nu2, epsilon_total,
    prefix .. "/denominator_base", dtype)
  local denominator = tf.sqrt(graph, denominator_base,
    prefix .. "/denominator", dtype)
  local normalized = tf.div(graph, input, denominator,
    prefix .. "/normalized", dtype)
  local scaled = tf.mul(graph, gamma.read, normalized, prefix .. "/scaled",
    dtype)
  local output = tf.add(graph, scaled, beta.read, prefix .. "/output", dtype)
  return {
    output = output,
    gamma = gamma,
    beta = beta,
    learned_epsilon = learned_epsilon,
    variables = variables,
    initializers = initializers,
    axis = resolved,
    epsilon = epsilon,
  }
end

Layers.FilterResponseNormalization = Layers.filter_response_normalization

local function random_uniform_value(bound)
  return (math.random() * 2 - 1) * bound
end

local function random_array(shape, bound, depth)
  depth = depth or 1
  if depth > #shape then return random_uniform_value(bound) end
  local result = {}
  for index = 1, shape[depth] do
    result[index] = random_array(shape, bound, depth + 1)
  end
  return result
end

local function random_standard_normal(graph, shape, name, dtype, seed, seed2)
  local desc = graph:new_operation("RandomStandardNormal", name)
  desc:add_input(tf.constant(graph, shape, name .. "/shape", "int32"))
  desc:set_type("dtype", dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", seed2 or 0)
  return desc:finish()
end

local function scaled_noise(graph, shape, name, dtype, seed, seed2)
  local noise = random_standard_normal(graph, shape, name .. "/normal", dtype,
    seed, seed2)
  local absolute = tf.abs(graph, noise, name .. "/absolute", dtype)
  local root = tf.sqrt(graph, absolute, name .. "/root", dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local nonnegative = tf.greater_equal(graph, noise, zero,
    name .. "/nonnegative", dtype)
  local negative = tf.mul(graph, tf.constant(graph, -1,
    name .. "/negative_one", dtype), root, name .. "/negative", dtype)
  return tf.where(graph, nonnegative, root, negative, name, dtype)
end

local function noisy_dense_activation(graph, input, activation, name, dtype)
  if activation == nil or activation == "linear" then return input end
  if type(activation) == "function" then
    return activation(graph, input, name, dtype)
  end
  local supported = {
    relu = tf.nn.relu,
    relu6 = tf.nn.relu6,
    sigmoid = tf.nn.sigmoid,
    tanh = tf.nn.tanh,
    elu = tf.nn.elu,
    softplus = tf.nn.softplus,
  }
  local fn = supported[activation]
  if fn == nil then
    error("noisy_dense activation must be linear, relu, relu6, sigmoid, " ..
      "tanh, elu, or softplus", 3)
  end
  return fn(graph, input, name, dtype)
end

-- Noisy dense layer.  The layer learns a mean kernel/bias plus a sigma
-- kernel/bias and injects factorised (or independent) Gaussian noise between
-- them, following tfa.layers.NoisyDense.
function Layers.noisy_dense(graph, input, units, options)
  options = options or {}
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error("noisy_dense requires units to be a positive integer", 3)
  end
  local input_shape = options.input_shape or input.shape
  if type(input_shape) ~= "table" or #input_shape < 2 then
    error("noisy_dense requires options.input_shape with rank >= 2", 3)
  end
  local input_dim = input_shape[#input_shape]
  if type(input_dim) ~= "number" or input_dim % 1 ~= 0 or input_dim < 1 then
    error("noisy_dense requires a defined input feature dimension", 3)
  end
  local name = options.name or "noisy_dense"
  local dtype = options.dtype or input.dtype or "float32"
  local sigma = options.sigma
  if sigma == nil then sigma = 0.5 end
  if type(sigma) ~= "number" or sigma ~= sigma or sigma < 0 or sigma > 1 then
    error("noisy_dense sigma must be a number in [0, 1]", 3)
  end
  local factorised = options.use_factorised ~= false
  local use_bias = options.use_bias ~= false
  local mu_bound, sigma_init
  if factorised then
    mu_bound = 1 / math.sqrt(input_dim)
    sigma_init = sigma / math.sqrt(input_dim)
  else
    mu_bound = math.sqrt(3 / input_dim)
    sigma_init = 0.017
  end
  local kernel_shape = { input_dim, units }
  local bias_shape = { units }
  local mu_kernel = tf.variable(graph, random_array(kernel_shape, mu_bound),
    name .. "/mu_kernel", { dtype = dtype })
  local sigma_kernel = tf.variable(graph,
    filled(kernel_shape, sigma_init), name .. "/sigma_kernel",
    { dtype = dtype })
  local variables = { mu_kernel, sigma_kernel }
  local initializers = { mu_kernel.initializer, sigma_kernel.initializer }
  local mu_bias, sigma_bias, bias
  if use_bias then
    mu_bias = tf.variable(graph, random_array(bias_shape, mu_bound),
      name .. "/mu_bias", { dtype = dtype })
    sigma_bias = tf.variable(graph, filled(bias_shape, sigma_init),
      name .. "/sigma_bias", { dtype = dtype })
    variables[#variables + 1] = mu_bias
    variables[#variables + 1] = sigma_bias
    initializers[#initializers + 1] = mu_bias.initializer
    initializers[#initializers + 1] = sigma_bias.initializer
  end
  local eps_kernel, eps_bias
  if options.remove_noise == true then
    eps_kernel = tf.constant(graph, filled(kernel_shape, 0),
      name .. "/eps_kernel", dtype)
    eps_bias = tf.constant(graph, filled(bias_shape, 0),
      name .. "/eps_bias", dtype)
  elseif options.noise_kernel ~= nil or options.noise_bias ~= nil then
    if options.noise_kernel == nil or
        (use_bias and options.noise_bias == nil) then
      error("noisy_dense requires both noise_kernel and noise_bias", 3)
    end
    eps_kernel = options.noise_kernel
    eps_bias = options.noise_bias or tf.constant(graph, filled(bias_shape, 0),
      name .. "/eps_bias_zero", dtype)
  elseif factorised then
    local incoming = scaled_noise(graph, { input_dim, 1 },
      name .. "/incoming_noise", dtype, options.seed, options.seed2)
    local outgoing = scaled_noise(graph, { 1, units },
      name .. "/outgoing_noise", dtype, options.seed, options.seed2)
    eps_kernel = tf.matmul(graph, incoming, outgoing, name .. "/eps_kernel",
      dtype)
    eps_bias = tf.squeeze(graph, outgoing, 0, name .. "/eps_bias", dtype)
  else
    eps_kernel = random_standard_normal(graph, kernel_shape,
      name .. "/eps_kernel", dtype, options.seed, options.seed2)
    eps_bias = random_standard_normal(graph, bias_shape, name .. "/eps_bias",
      dtype, options.seed, options.seed2)
  end
  local kernel = tf.add(graph, mu_kernel.read, tf.mul(graph,
    sigma_kernel.read, eps_kernel, name .. "/sigma_eps_kernel", dtype),
    name .. "/kernel", dtype)
  if use_bias then
    bias = tf.add(graph, mu_bias.read, tf.mul(graph, sigma_bias.read,
      eps_bias, name .. "/sigma_eps_bias", dtype), name .. "/bias", dtype)
  end
  local flat_input = tf.reshape(graph, input, { -1, input_dim },
    name .. "/flat_input", dtype)
  local output = tf.matmul(graph, flat_input, kernel, name .. "/matmul", dtype)
  if use_bias then
    output = tf.add(graph, output, bias, name .. "/biased", dtype)
  end
  local output_shape = {}
  for index = 1, #input_shape do output_shape[index] = input_shape[index] end
  output_shape[1] = -1
  output_shape[#output_shape] = units
  output = tf.reshape(graph, output, output_shape, name .. "/output", dtype)
  output = noisy_dense_activation(graph, output, options.activation,
    name .. "/activation", dtype)
  return {
    output = output,
    kernel = kernel,
    bias = bias,
    eps_kernel = eps_kernel,
    eps_bias = eps_bias,
    mu_kernel = mu_kernel,
    sigma_kernel = sigma_kernel,
    mu_bias = mu_bias,
    sigma_bias = sigma_bias,
    variables = variables,
    initializers = initializers,
    units = units,
    input_dim = input_dim,
    use_factorised = factorised,
    use_bias = use_bias,
  }
end

Layers.NoisyDense = Layers.noisy_dense

local function rsqrt(graph, input, name, dtype)
  local desc = graph:new_operation("Rsqrt", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

-- Project vectors into the Poincare ball with norm <= 1 - epsilon, following
-- tfa.layers.PoincareNormalize.  Each slice along options.axis is normalized
-- independently; slices already inside the ball are unchanged.
function Layers.poincare_normalize(graph, input, options)
  options = options or {}
  local name = options.name or "poincare_normalize"
  local dtype = options.dtype or input.dtype or "float32"
  local epsilon = options.epsilon
  if epsilon == nil then epsilon = 1e-5 end
  if type(epsilon) ~= "number" or epsilon ~= epsilon or epsilon <= 0 or
      epsilon >= 1 or epsilon == math.huge then
    error("poincare_normalize epsilon must be in (0, 1)", 3)
  end
  local axis = options.axis
  if axis == nil then axis = 1 end
  if type(axis) == "number" then axis = { axis } end
  if type(axis) ~= "table" or #axis == 0 then
    error("poincare_normalize axis must be an integer or list", 3)
  end
  for _, value in ipairs(axis) do
    if type(value) ~= "number" or value % 1 ~= 0 then
      error("poincare_normalize axis entries must be integers", 3)
    end
  end
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local square_sum = tf.reduce_sum(graph, squared, axis,
    name .. "/square_sum", dtype, true)
  local inverse_norm = rsqrt(graph, square_sum, name .. "/inverse_norm", dtype)
  local boundary = tf.constant(graph, 1 - epsilon, name .. "/boundary", dtype)
  local scale = Ops.minimum(graph, tf.mul(graph, inverse_norm, boundary,
    name .. "/scaled_inverse_norm", dtype), tf.constant(graph, 1,
    name .. "/one", dtype), name .. "/scale", dtype)
  return {
    output = tf.mul(graph, input, scale, name .. "/output", dtype),
    axis = axis,
    epsilon = epsilon,
  }
end

Layers.PoincareNormalize = Layers.poincare_normalize

-- Thresholded Linear Unit, following tfa.layers.TLU.  Each non-batch
-- coordinate has a learned threshold tau; the optional affine form adds a
-- learned slope alpha to the threshold.
function Layers.tlu(graph, input, options)
  options = options or {}
  local input_shape = options.input_shape or input.shape
  if type(input_shape) ~= "table" or #input_shape < 2 then
    error("tlu requires options.input_shape with rank >= 2", 3)
  end
  local name = options.name or "tlu"
  local dtype = options.dtype or input.dtype or "float32"
  local parameter_shape = {}
  for index = 2, #input_shape do
    parameter_shape[#parameter_shape + 1] = input_shape[index]
  end
  local tau_value = options.tau or 0
  local alpha_value = options.alpha or 0
  for _, value in ipairs({ tau_value, alpha_value }) do
    if type(value) ~= "number" or value ~= value or value == math.huge or
        value == -math.huge then
      error("tlu tau and alpha must be finite numbers", 3)
    end
  end
  local tau = tf.variable(graph, filled(parameter_shape, tau_value),
    name .. "/tau", { dtype = dtype })
  local variables = { tau }
  local initializers = { tau.initializer }
  local alpha
  if options.affine == true then
    alpha = tf.variable(graph, filled(parameter_shape, alpha_value),
      name .. "/alpha", { dtype = dtype })
    variables[#variables + 1] = alpha
    initializers[#initializers + 1] = alpha.initializer
  end
  local threshold = tau.read
  if alpha ~= nil then
    threshold = tf.add(graph, threshold, tf.mul(graph, alpha.read, input,
      name .. "/alpha_term", dtype), name .. "/affine_threshold", dtype)
  end
  return {
    output = Ops.maximum(graph, input, threshold, name .. "/output", dtype),
    tau = tau,
    alpha = alpha,
    variables = variables,
    initializers = initializers,
  }
end

Layers.TLU = Layers.tlu

-- Polynomial crossing layer from tfa.layers.PolynomialCrossing.  It takes the
-- original input x0 and the previous crossing x and returns
-- x0 * (W x + diag_scale * x) + bias + x.
function Layers.polynomial_crossing(graph, x0, x, options)
  options = options or {}
  local input_shape = options.input_shape or x0.shape
  if type(input_shape) ~= "table" then
    error("polynomial_crossing requires options.input_shape", 3)
  end
  local input_dim = input_shape[#input_shape]
  if type(input_dim) ~= "number" or input_dim % 1 ~= 0 or input_dim < 1 then
    error("polynomial_crossing requires a defined input dimension", 3)
  end
  local name = options.name or "polynomial_crossing"
  local dtype = options.dtype or x0.dtype or "float32"
  local projection_dim = options.projection_dim
  local diag_scale = options.diag_scale or 0
  if type(diag_scale) ~= "number" or diag_scale ~= diag_scale or
      diag_scale < 0 or diag_scale == math.huge then
    error("polynomial_crossing diag_scale must be finite and non-negative", 3)
  end
  local bound = 1 / math.sqrt(input_dim)
  local variables, initializers = {}, {}
  local kernel, kernel_u, kernel_v
  if projection_dim == nil then
    kernel = tf.variable(graph, random_array({ input_dim, input_dim }, bound),
      name .. "/kernel", { dtype = dtype })
    variables[#variables + 1] = kernel
    initializers[#initializers + 1] = kernel.initializer
  else
    if type(projection_dim) ~= "number" or projection_dim % 1 ~= 0 or
        projection_dim < 1 or projection_dim > input_dim / 2 then
      error("polynomial_crossing projection_dim must be a positive integer " ..
        "at most half the input dimension", 3)
    end
    kernel_u = tf.variable(graph,
      random_array({ input_dim, projection_dim }, bound),
      name .. "/kernel_u", { dtype = dtype })
    kernel_v = tf.variable(graph,
      random_array({ projection_dim, input_dim }, bound),
      name .. "/kernel_v", { dtype = dtype })
    variables[#variables + 1] = kernel_u
    variables[#variables + 1] = kernel_v
    initializers[#initializers + 1] = kernel_u.initializer
    initializers[#initializers + 1] = kernel_v.initializer
  end
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ input_dim }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
  end
  local product
  if projection_dim == nil then
    product = tf.matmul(graph, x, kernel.read, name .. "/product", dtype)
  else
    local projected = tf.matmul(graph, x, kernel_u.read,
      name .. "/projected", dtype)
    product = tf.matmul(graph, projected, kernel_v.read,
      name .. "/product", dtype)
  end
  if diag_scale ~= 0 then
    product = tf.add(graph, product, tf.mul(graph, x,
      tf.constant(graph, diag_scale, name .. "/diag_scale", dtype),
      name .. "/diagonal", dtype), name .. "/scaled_product", dtype)
  end
  local output = tf.add(graph, tf.mul(graph, x0, product,
    name .. "/crossed", dtype), x, name .. "/residual", dtype)
  if bias ~= nil then
    output = tf.add(graph, output, bias.read, name .. "/output", dtype)
  end
  return {
    output = output,
    kernel = kernel,
    kernel_u = kernel_u,
    kernel_v = kernel_v,
    bias = bias,
    variables = variables,
    initializers = initializers,
  }
end

Layers.PolynomialCrossing = Layers.polynomial_crossing

local function dynamic_reshape(graph, input, shape, name, dtype)
  local desc = graph:new_operation("Reshape", name)
  desc:add_input(input)
  desc:add_input(shape)
  desc:set_type("T", dtype)
  desc:set_type("Tshape", "int32")
  return desc:finish()
end

local function sparsemax_last(graph, logits, name, dtype, rank)
  local shape = tf.shape(graph, logits, name .. "/shape", dtype)
  local prefix = tf.slice(graph, shape, { 0 }, { rank - 1 },
    name .. "/prefix", "int32")
  local observations = tf.reduce_prod(graph, prefix, { 0 },
    name .. "/observations", "int32", false)
  local dimensions = tf.gather(graph, shape,
    tf.constant(graph, rank - 1, name .. "/dimension_index", "int32"), 0,
    name .. "/dimensions", "int32")
  local matrix_shape = tf.stack(graph, { observations, dimensions }, 0,
    name .. "/matrix_shape", "int32")
  local z = dynamic_reshape(graph, logits, matrix_shape, name .. "/matrix",
    dtype)
  local top_desc = graph:new_operation("TopKV2", name .. "/top_k")
  top_desc:add_input(z)
  top_desc:add_input(dimensions)
  top_desc:set_type("T", dtype)
  top_desc:set_bool("sorted", true)
  local top = top_desc:finish()
  local z_sorted = { oper = top.oper, index = 0, name = name .. "/top_k:0",
    dtype = dtype }
  local cumsum_desc = graph:new_operation("Cumsum", name .. "/cumsum")
  cumsum_desc:add_input(z_sorted)
  cumsum_desc:add_input(tf.constant(graph, -1, name .. "/cumsum_axis",
    "int32"))
  cumsum_desc:set_type("T", dtype)
  cumsum_desc:set_type("Tidx", "int32")
  cumsum_desc:set_bool("exclusive", false)
  cumsum_desc:set_bool("reverse", false)
  local z_cumsum = cumsum_desc:finish()
  local range_desc = graph:new_operation("Range", name .. "/range")
  range_desc:add_input(tf.constant(graph, 0, name .. "/range_start", "int32"))
  range_desc:add_input(dimensions)
  range_desc:add_input(tf.constant(graph, 1, name .. "/range_delta", "int32"))
  range_desc:set_type("Tidx", "int32")
  local indices = range_desc:finish()
  local k = tf.add(graph, tf.cast(graph, indices, "int32", dtype,
    name .. "/range_float"), tf.constant(graph, 1, name .. "/one", dtype),
    name .. "/k", dtype)
  local one_plus = tf.add(graph, tf.constant(graph, 1, name .. "/one_plus",
    dtype), tf.mul(graph, k, z_sorted, name .. "/weighted_sorted", dtype),
    name .. "/one_plus_weighted", dtype)
  local comparison = Ops.greater(graph, one_plus, z_cumsum,
    name .. "/comparison", dtype)
  local comparison_int = tf.cast(graph, comparison, "bool", "int32",
    name .. "/comparison_int")
  local k_z = tf.reduce_sum(graph, comparison_int, { 1 }, name .. "/k_z",
    "int32", false)
  local k_safe = Ops.maximum(graph, k_z,
    tf.constant(graph, 1, name .. "/k_one", "int32"), name .. "/k_safe",
    "int32")
  local observation_range_desc = graph:new_operation("Range",
    name .. "/observation_range")
  observation_range_desc:add_input(tf.constant(graph, 0,
    name .. "/observation_start", "int32"))
  observation_range_desc:add_input(observations)
  observation_range_desc:add_input(tf.constant(graph, 1,
    name .. "/observation_delta", "int32"))
  observation_range_desc:set_type("Tidx", "int32")
  local observation_indices = observation_range_desc:finish()
  local gather_indices = tf.stack(graph, {
    observation_indices,
    tf.sub(graph, k_safe, tf.constant(graph, 1, name .. "/index_one",
      "int32"), name .. "/k_index", "int32"),
  }, 1, name .. "/gather_indices", "int32")
  local gather_desc = graph:new_operation("GatherNd", name .. "/gather")
  gather_desc:add_input(z_cumsum)
  gather_desc:add_input(gather_indices)
  gather_desc:set_type("Tparams", dtype)
  gather_desc:set_type("Tindices", "int32")
  local tau_sum = gather_desc:finish()
  local tau = tf.div(graph, tf.sub(graph, tau_sum,
    tf.constant(graph, 1, name .. "/tau_one", dtype), name .. "/tau_numerator",
    dtype), tf.cast(graph, k_z, "int32", dtype, name .. "/k_z_float"),
    name .. "/tau", dtype)
  local shifted = tf.sub(graph, z, tf.expand_dims(graph, tau, 1,
    name .. "/tau_expanded", dtype), name .. "/shifted", dtype)
  local sparse = Ops.maximum(graph, shifted,
    tf.constant(graph, 0, name .. "/sparse_zero", dtype), name .. "/sparse",
    dtype)
  local original_shape = tf.shape(graph, logits, name .. "/original_shape",
    dtype)
  return dynamic_reshape(graph, sparse, original_shape, name .. "/output",
    dtype)
end

-- Sparsemax activation, following tfa.layers.Sparsemax.  The projection is
-- applied along options.axis (default last) using a stable sort/cumsum.
function Layers.sparsemax(graph, input, options)
  options = options or {}
  local name = options.name or "sparsemax"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" then
    error(name .. " requires a float32 or float64 input", 3)
  end
  local input_shape = options.input_shape or input.shape
  local rank = type(input_shape) == "table" and #input_shape or 2
  if rank < 2 then
    error(name .. " requires an input of rank at least 2", 3)
  end
  local axis = options.axis or -1
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error(name .. " axis must be an integer", 3)
  end
  if axis < 0 then axis = axis + rank end
  if axis < 0 or axis >= rank then
    error(name .. " axis is out of range", 3)
  end
  if axis == rank - 1 then
    return {
      output = sparsemax_last(graph, input, name, dtype, rank),
      axis = axis,
    }
  end
  local perm = {}
  for index = 0, rank - 1 do
    if index ~= axis then perm[#perm + 1] = index end
  end
  perm[#perm + 1] = axis
  local inverse = {}
  for index = 1, rank do inverse[perm[index] + 1] = index - 1 end
  local transposed = tf.transpose(graph, input, perm, name .. "/transpose",
    dtype)
  local output = sparsemax_last(graph, transposed, name .. "/projected", dtype,
    rank)
  output = tf.transpose(graph, output, inverse, name .. "/output", dtype)
  return { output = output, axis = axis }
end

Layers.Sparsemax = Layers.sparsemax

local function pooling_2d(graph, input, output_size, options, reduce,
    reducer_name)
  options = options or {}
  local name = options.name or reducer_name .. "_pooling_2d"
  local dtype = options.dtype or input.dtype or "float32"
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  local bins = output_size
  if type(bins) == "number" then bins = { bins, bins } end
  if type(bins) ~= "table" or #bins ~= 2 then
    error(name .. " output_size must be an integer or {rows, cols}", 3)
  end
  for _, value in ipairs(bins) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " output_size entries must be positive integers", 3)
    end
  end
  local input_shape = options.input_shape or input.shape
  if type(input_shape) == "table" then
    if #input_shape ~= 4 then
      error(name .. " requires rank-4 inputs", 3)
    end
    local height, width
    if data_format == "channels_last" then
      height, width = input_shape[2], input_shape[3]
    else
      height, width = input_shape[3], input_shape[4]
    end
    if height % bins[1] ~= 0 or width % bins[2] ~= 0 then
      error(name .. " input height and width must be divisible by output_size",
        3)
    end
  end
  local height_axis = data_format == "channels_last" and 1 or 2
  local width_axis = data_format == "channels_last" and 2 or 3
  local row_splits = tf.split(graph, input, bins[1], height_axis,
    name .. "/rows", dtype)
  local rows = tf.stack(graph, row_splits, height_axis, name .. "/row_stack",
    dtype)
  local column_splits = tf.split(graph, rows, bins[2], width_axis + 1,
    name .. "/columns", dtype)
  local cells = tf.stack(graph, column_splits, width_axis + 1,
    name .. "/column_stack", dtype)
  local axes
  if data_format == "channels_last" then
    axes = { 2, 4 }
  else
    axes = { 3, 5 }
  end
  return reduce(graph, cells, axes, name .. "/output", dtype, false)
end

function Layers.adaptive_average_pooling_2d(graph, input, output_size, options)
  return pooling_2d(graph, input, output_size, options, tf.reduce_mean,
    "adaptive_average")
end

Layers.AdaptiveAveragePooling2D = Layers.adaptive_average_pooling_2d

function Layers.adaptive_max_pooling_2d(graph, input, output_size, options)
  return pooling_2d(graph, input, output_size, options, tf.reduce_max,
    "adaptive_max")
end

Layers.AdaptiveMaxPooling2D = Layers.adaptive_max_pooling_2d

local function pooling_1d(graph, input, output_size, options, reduce,
    reducer_name)
  options = options or {}
  local name = options.name or reducer_name .. "_pooling_1d"
  local dtype = options.dtype or input.dtype or "float32"
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  local bins = output_size
  if type(bins) ~= "number" or bins % 1 ~= 0 or bins < 1 then
    error(name .. " output_size must be a positive integer", 3)
  end
  local input_shape = options.input_shape or input.shape
  local length
  if type(input_shape) == "table" then
    if #input_shape ~= 3 then
      error(name .. " requires rank-3 inputs", 3)
    end
    length = data_format == "channels_last" and input_shape[2] or
      input_shape[3]
    if length % bins ~= 0 then
      error(name .. " input length must be divisible by output_size", 3)
    end
  end
  local length_axis = data_format == "channels_last" and 1 or 2
  local splits = tf.split(graph, input, bins, length_axis, name .. "/splits",
    dtype)
  local cells = tf.stack(graph, splits, length_axis, name .. "/stack", dtype)
  return reduce(graph, cells, { length_axis + 1 }, name .. "/output", dtype,
    false)
end

function Layers.adaptive_average_pooling_1d(graph, input, output_size, options)
  return pooling_1d(graph, input, output_size, options, tf.reduce_mean,
    "adaptive_average")
end

Layers.AdaptiveAveragePooling1D = Layers.adaptive_average_pooling_1d

function Layers.adaptive_max_pooling_1d(graph, input, output_size, options)
  return pooling_1d(graph, input, output_size, options, tf.reduce_max,
    "adaptive_max")
end

Layers.AdaptiveMaxPooling1D = Layers.adaptive_max_pooling_1d

local function pooling_3d(graph, input, output_size, options, reduce,
    reducer_name)
  options = options or {}
  local name = options.name or reducer_name .. "_pooling_3d"
  local dtype = options.dtype or input.dtype or "float32"
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  local bins = output_size
  if type(bins) == "number" then bins = { bins, bins, bins } end
  if type(bins) ~= "table" or #bins ~= 3 then
    error(name .. " output_size must be an integer or {depth, rows, cols}", 3)
  end
  for _, value in ipairs(bins) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " output_size entries must be positive integers", 3)
    end
  end
  local input_shape = options.input_shape or input.shape
  if type(input_shape) == "table" then
    if #input_shape ~= 5 then
      error(name .. " requires rank-5 inputs", 3)
    end
    local depth, height, width
    if data_format == "channels_last" then
      depth, height, width = input_shape[2], input_shape[3], input_shape[4]
    else
      depth, height, width = input_shape[3], input_shape[4], input_shape[5]
    end
    if depth % bins[1] ~= 0 or height % bins[2] ~= 0 or
        width % bins[3] ~= 0 then
      error(name .. " spatial dimensions must be divisible by output_size", 3)
    end
  end
  local depth_axis = data_format == "channels_last" and 1 or 2
  local height_axis = data_format == "channels_last" and 2 or 3
  local width_axis = data_format == "channels_last" and 3 or 4
  local depth_parts = tf.split(graph, input, bins[1], depth_axis,
    name .. "/depth_splits", dtype)
  local depth_stack = tf.stack(graph, depth_parts, depth_axis,
    name .. "/depth_stack", dtype)
  local height_parts = tf.split(graph, depth_stack, bins[2], height_axis + 1,
    name .. "/height_splits", dtype)
  local height_stack = tf.stack(graph, height_parts, height_axis + 1,
    name .. "/height_stack", dtype)
  local width_parts = tf.split(graph, height_stack, bins[3], width_axis + 2,
    name .. "/width_splits", dtype)
  local cells = tf.stack(graph, width_parts, width_axis + 2,
    name .. "/width_stack", dtype)
  local axes = data_format == "channels_last" and { 2, 4, 6 } or { 3, 5, 7 }
  return reduce(graph, cells, axes, name .. "/output", dtype, false)
end

function Layers.adaptive_average_pooling_3d(graph, input, output_size, options)
  return pooling_3d(graph, input, output_size, options, tf.reduce_mean,
    "adaptive_average")
end

Layers.AdaptiveAveragePooling3D = Layers.adaptive_average_pooling_3d

function Layers.adaptive_max_pooling_3d(graph, input, output_size, options)
  return pooling_3d(graph, input, output_size, options, tf.reduce_max,
    "adaptive_max")
end

Layers.AdaptiveMaxPooling3D = Layers.adaptive_max_pooling_3d

local function scalar_dimension(graph, tensor, index, name, dtype)
  local shape = tf.shape(graph, tensor, name .. "/shape", dtype)
  return tf.gather(graph, shape,
    tf.constant(graph, index, name .. "/index", "int32"), 0, name, "int32")
end

-- NetVLAD aggregation layer, following tfa.layers.NetVLAD.
function Layers.netvlad(graph, input, num_clusters, options)
  options = options or {}
  if type(num_clusters) ~= "number" or num_clusters % 1 ~= 0 or
      num_clusters < 1 then
    error("netvlad requires a positive integer cluster count", 3)
  end
  local input_shape = options.input_shape or input.shape
  if type(input_shape) ~= "table" or #input_shape ~= 3 then
    error("netvlad requires options.input_shape with rank 3", 3)
  end
  local frames = input_shape[2]
  local feature_dim = input_shape[3]
  if type(frames) ~= "number" or type(feature_dim) ~= "number" or
      frames < 1 or feature_dim < 1 then
    error("netvlad requires static time and feature dimensions", 3)
  end
  local name = options.name or "netvlad"
  local dtype = options.dtype or input.dtype or "float32"
  local bound = 1 / math.sqrt(feature_dim)
  local kernel = tf.variable(graph,
    random_array({ feature_dim, num_clusters }, bound), name .. "/kernel",
    { dtype = dtype })
  local bias = tf.variable(graph, filled({ num_clusters }, 0),
    name .. "/bias", { dtype = dtype })
  local centers = tf.variable(graph,
    random_array({ 1, feature_dim, num_clusters }, bound),
    name .. "/cluster_centers", { dtype = dtype })
  local variables = { kernel, bias, centers }
  local initializers = { kernel.initializer, bias.initializer,
    centers.initializer }
  local flat = tf.reshape(graph, input, { -1, feature_dim },
    name .. "/flat", dtype)
  local assignment = tf.nn.softmax(graph, tf.add(graph, tf.matmul(graph, flat,
    kernel.read, name .. "/assignment_logits", dtype), bias.read,
    name .. "/assignment_biased", dtype), name .. "/assignment", dtype)
  assignment = tf.reshape(graph, assignment, { -1, frames, num_clusters },
    name .. "/assignment_reshaped", dtype)
  local assignment_transposed = tf.transpose(graph, assignment, { 0, 2, 1 },
    name .. "/assignment_transposed", dtype)
  local weighted = tf.batch_matmul(graph, assignment_transposed, input,
    name .. "/weighted_frames", dtype)
  local b = tf.transpose(graph, weighted, { 0, 2, 1 },
    name .. "/weighted_transposed", dtype)
  local a_sum = tf.reduce_sum(graph, assignment, { 1 },
    name .. "/assignment_sum", dtype, true)
  local a = tf.mul(graph, a_sum, centers.read, name .. "/center_sum", dtype)
  local vlad = tf.sub(graph, b, a, name .. "/vlad", dtype)
  local squared = tf.square(graph, vlad, name .. "/squared", dtype)
  local norm = tf.sqrt(graph, tf.reduce_sum(graph, squared, { 1 },
    name .. "/feature_norm_squared", dtype, true),
    name .. "/feature_norm", dtype)
  vlad = tf.div(graph, vlad, Ops.maximum(graph, norm,
    tf.constant(graph, 1e-12, name .. "/epsilon", dtype),
    name .. "/safe_norm", dtype), name .. "/feature_normalized", dtype)
  vlad = tf.reshape(graph, vlad, { -1, feature_dim * num_clusters },
    name .. "/flattened", dtype)
  local flat_squared = tf.square(graph, vlad, name .. "/flat_squared", dtype)
  local flat_norm = tf.sqrt(graph, tf.reduce_sum(graph, flat_squared, { 1 },
    name .. "/flat_norm_squared", dtype, true), name .. "/flat_norm", dtype)
  local output = tf.div(graph, vlad, Ops.maximum(graph, flat_norm,
    tf.constant(graph, 1e-12, name .. "/flat_epsilon", dtype),
    name .. "/flat_safe_norm", dtype), name, dtype)
  return {
    output = output,
    kernel = kernel,
    bias = bias,
    cluster_centers = centers,
    variables = variables,
    initializers = initializers,
  }
end

Layers.NetVLAD = Layers.netvlad

local function int_range(graph, limit, name)
  local desc = graph:new_operation("Range", name)
  desc:add_input(tf.constant(graph, 0, name .. "/start", "int32"))
  desc:add_input(limit)
  desc:add_input(tf.constant(graph, 1, name .. "/delta", "int32"))
  desc:set_type("Tidx", "int32")
  return desc:finish()
end

local function floor_div(graph, a, b, name)
  local desc = graph:new_operation("FloorDiv", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", "int32")
  return desc:finish()
end

local function int_mod(graph, a, b, name)
  local desc = graph:new_operation("FloorMod", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", "int32")
  return desc:finish()
end

-- MaxUnpooling2D, following tfa.layers.MaxUnpooling2D.  `mask` is the argmax
-- output of a matching max-pooling operation.
function Layers.max_unpooling_2d(graph, updates, mask, options)
  options = options or {}
  local name = options.name or "max_unpooling_2d"
  local dtype = options.dtype or updates.dtype or "float32"
  local pool_size = options.pool_size or { 2, 2 }
  local strides = options.strides or { 2, 2 }
  if type(pool_size) == "number" then pool_size = { pool_size, pool_size } end
  if type(strides) == "number" then strides = { strides, strides } end
  for _, pair in ipairs({ pool_size, strides }) do
    if type(pair) ~= "table" or #pair ~= 2 then
      error(name .. " pool_size and strides must be pairs", 3)
    end
    for _, value in ipairs(pair) do
      if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
        error(name .. " pool_size and strides must be positive integers", 3)
      end
    end
  end
  local padding = string.upper(options.padding or "SAME")
  if padding ~= "SAME" and padding ~= "VALID" then
    error(name .. " padding must be 'SAME' or 'VALID'", 3)
  end
  local batch = scalar_dimension(graph, updates, 0, name .. "/batch", dtype)
  local height = scalar_dimension(graph, updates, 1, name .. "/height", dtype)
  local width = scalar_dimension(graph, updates, 2, name .. "/width", dtype)
  local channels = scalar_dimension(graph, updates, 3, name .. "/channels",
    dtype)
  local one_int = tf.constant(graph, 1, name .. "/one_int", "int32")
  local out_height, out_width
  if padding == "SAME" then
    out_height = tf.mul(graph, height, tf.constant(graph, strides[1],
      name .. "/stride_h", "int32"), name .. "/out_height", "int32")
    out_width = tf.mul(graph, width, tf.constant(graph, strides[2],
      name .. "/stride_w", "int32"), name .. "/out_width", "int32")
  else
    out_height = tf.add(graph, tf.mul(graph, tf.sub(graph, height, one_int,
      name .. "/height_minus_one", "int32"), tf.constant(graph, strides[1],
      name .. "/stride_h", "int32"), name .. "/valid_height", "int32"),
      tf.constant(graph, pool_size[1], name .. "/pool_h", "int32"),
      name .. "/out_height", "int32")
    out_width = tf.add(graph, tf.mul(graph, tf.sub(graph, width, one_int,
      name .. "/width_minus_one", "int32"), tf.constant(graph, strides[2],
      name .. "/stride_w", "int32"), name .. "/valid_width", "int32"),
      tf.constant(graph, pool_size[2], name .. "/pool_w", "int32"),
      name .. "/out_width", "int32")
  end
  local output_shape = pack_int32(graph, { batch, out_height, out_width,
    channels }, name .. "/output_shape")
  local mask_int = tf.cast(graph, mask, mask.dtype or "int32", "int32",
    name .. "/mask_int")
  local zero = tf.constant(graph, 0, name .. "/zero", "int32")
  local one_mask = tf.add(graph, tf.mul(graph, mask_int, zero,
    name .. "/mask_zero", "int32"), one_int, name .. "/one_mask", "int32")
  local batch_range = int_range(graph, batch, name .. "/batch_range")
  local batch_shape = pack_int32(graph, { batch, 1, 1, 1 },
    name .. "/batch_range_shape")
  batch_range = dynamic_reshape(graph, batch_range, batch_shape,
    name .. "/batch_range_reshaped", "int32")
  local batch_indices = tf.mul(graph, one_mask, batch_range,
    name .. "/batch_indices", "int32")
  local feature_range = int_range(graph, channels, name .. "/feature_range")
  local feature_indices = tf.mul(graph, one_mask, feature_range,
    name .. "/feature_indices", "int32")
  local area = tf.mul(graph, out_width, channels, name .. "/area", "int32")
  local y = floor_div(graph, mask_int, area, name .. "/y")
  local x = int_mod(graph, floor_div(graph, mask_int, channels, name .. "/x_raw"),
    out_width, name .. "/x")
  local indices = tf.stack(graph, { batch_indices, y, x, feature_indices }, 3,
    name .. "/indices_grid", "int32")
  local updates_size = tf.reshape(graph, updates, { -1 }, name .. "/updates_flat",
    dtype)
  local indices_flat = tf.reshape(graph, indices, { -1, 4 },
    name .. "/indices_flat", "int32")
  local desc = graph:new_operation("ScatterNd", name .. "/scatter")
  desc:add_input(indices_flat)
  desc:add_input(updates_size)
  desc:add_input(output_shape)
  desc:set_type("T", dtype)
  desc:set_type("Tindices", "int32")
  return desc:finish()
end

Layers.MaxUnpooling2D = Layers.max_unpooling_2d

-- Snake layer with a trainable scalar frequency, following tfa.layers.Snake.
function Layers.snake(graph, input, options)
  options = options or {}
  local name = options.name or "snake"
  local dtype = options.dtype or input.dtype or "float32"
  local initial = options.frequency or 1
  if type(initial) ~= "number" or initial ~= initial or initial <= 0 or
      initial == math.huge then
    error("snake frequency must be a finite positive number", 3)
  end
  local Activations = require("tensorflow_addons.activations")
  local frequency = tf.variable(graph, initial, name .. "/frequency",
    { dtype = dtype })
  return {
    output = Activations.snake(graph, input, frequency.read,
      name .. "/output", dtype),
    frequency = frequency,
    variables = { frequency },
    initializers = { frequency.initializer },
  }
end

Layers.Snake = Layers.snake

-- GELU activation layer using the tanh approximation.
function Layers.gelu(graph, input, options)
  options = options or {}
  local Activations = require("tensorflow_addons.activations")
  local name = options.name or "gelu"
  return Activations.gelu(graph, input, name,
    options.dtype or input.dtype or "float32")
end

Layers.GELU = Layers.gelu

local function slice_4d(graph, input, begin_values, size_values, name, dtype)
  local desc = graph:new_operation("Slice", name)
  desc:add_input(input)
  desc:add_input(pack_int32(graph, begin_values, name .. "/begin"))
  desc:add_input(pack_int32(graph, size_values, name .. "/size"))
  desc:set_type("T", dtype)
  desc:set_type("Index", "int32")
  return desc:finish()
end

local function spatial_bin(graph, input, bin, data_format, name, dtype)
  local shape = tf.shape(graph, input, name .. "/shape", dtype)
  local function dim(index, label)
    return tf.gather(graph, shape,
      tf.constant(graph, index, name .. "/" .. label .. "_index", "int32"), 0,
      name .. "/" .. label, "int32")
  end
  local batch = dim(0, "batch")
  local channels = dim(data_format == "channels_last" and 3 or 1, "channels")
  local height = dim(data_format == "channels_last" and 1 or 2, "height")
  local width = dim(data_format == "channels_last" and 2 or 3, "width")
  local overflow_h = int_mod(graph, height, tf.constant(graph, bin[1],
    name .. "/bin_h", "int32"), name .. "/overflow_h")
  local overflow_w = int_mod(graph, width, tf.constant(graph, bin[2],
    name .. "/bin_w", "int32"), name .. "/overflow_w")
  local new_h = tf.sub(graph, height, overflow_h, name .. "/new_h", "int32")
  local new_w = tf.sub(graph, width, overflow_w, name .. "/new_w", "int32")
  local cropped
  if data_format == "channels_last" then
    cropped = slice_4d(graph, input, { 0, 0, 0, 0 },
      { batch, new_h, new_w, channels }, name .. "/crop", dtype)
  else
    cropped = slice_4d(graph, input, { 0, 0, 0, 0 },
      { batch, channels, new_h, new_w }, name .. "/crop", dtype)
  end
  local pooled = Layers.adaptive_average_pooling_2d(graph, cropped, bin,
    { data_format = data_format, name = name .. "/pool" })
  local product = bin[1] * bin[2]
  local target = pack_int32(graph, data_format == "channels_last" and
    { batch, product, channels } or { batch, channels, product },
    name .. "/target")
  return dynamic_reshape(graph, pooled, target, name .. "/bin", dtype)
end

-- Spatial pyramid pooling over adaptive average bins, following
-- tfa.layers.SpatialPyramidPooling2D.
function Layers.spatial_pyramid_pooling_2d(graph, input, bins, options)
  options = options or {}
  local name = options.name or "spatial_pyramid_pooling_2d"
  local dtype = options.dtype or input.dtype or "float32"
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  if type(bins) ~= "table" or #bins == 0 then
    error(name .. " requires a non-empty bins list", 3)
  end
  local normalized = {}
  for index, value in ipairs(bins) do
    local pair = value
    if type(value) == "number" then pair = { value, value } end
    if type(pair) ~= "table" or #pair ~= 2 then
      error(name .. " bins must be integers or {rows, cols} pairs", 3)
    end
    for _, entry in ipairs(pair) do
      if type(entry) ~= "number" or entry % 1 ~= 0 or entry < 1 then
        error(name .. " bin entries must be positive integers", 3)
      end
    end
    normalized[index] = pair
  end
  local outputs = {}
  for index, pair in ipairs(normalized) do
    outputs[index] = spatial_bin(graph, input, pair, data_format,
      name .. "/bin_" .. index, dtype)
  end
  return tf.concat(graph, outputs,
    data_format == "channels_last" and 1 or 2, name, dtype)
end

Layers.SpatialPyramidPooling2D = Layers.spatial_pyramid_pooling_2d

-- Echo State Network layer with a fixed reservoir.  The implementation unrolls
-- the static time dimension and scales the recurrent matrix by its Frobenius
-- norm, an upper bound on the spectral radius.
function Layers.esn(graph, input, units, options)
  options = options or {}
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error("esn requires a positive integer unit count", 3)
  end
  local input_shape = options.input_shape or input.shape
  if type(input_shape) ~= "table" or #input_shape ~= 3 then
    error("esn requires options.input_shape with rank 3", 3)
  end
  local batch, time, feature_dim = input_shape[1], input_shape[2],
    input_shape[3]
  for _, value in ipairs({ batch, time, feature_dim }) do
    if type(value) ~= "number" or value < 1 then
      error("esn requires static batch, time, and feature dimensions", 3)
    end
  end
  local name = options.name or "esn"
  local dtype = options.dtype or input.dtype or "float32"
  local connectivity = options.connectivity or 0.1
  local leaky = options.leaky or 1
  local spectral_radius = options.spectral_radius or 0.9
  for label, value in pairs({ connectivity = connectivity, leaky = leaky,
      spectral_radius = spectral_radius }) do
    if type(value) ~= "number" or value ~= value or value < 0 or value > 1 then
      error("esn " .. label .. " must be in [0, 1]", 3)
    end
  end
  local activation = options.activation or "tanh"
  if activation ~= "tanh" and activation ~= "linear" then
    error("esn activation must be 'tanh' or 'linear'", 3)
  end
  local bound = 1 / math.sqrt(feature_dim)
  local kernel = tf.variable(graph, random_array({ feature_dim, units }, bound),
    name .. "/kernel", { dtype = dtype })
  local recurrent_values = random_array({ units, units }, bound)
  local norm_squared = 0
  for row = 1, units do
    for column = 1, units do
      if math.random() > connectivity then
        recurrent_values[row][column] = 0
      end
      norm_squared = norm_squared +
        recurrent_values[row][column] * recurrent_values[row][column]
    end
  end
  local norm = math.sqrt(norm_squared)
  local scale = spectral_radius / math.max(norm, 1e-12)
  for row = 1, units do
    for column = 1, units do
      recurrent_values[row][column] = recurrent_values[row][column] * scale
    end
  end
  local recurrent = tf.variable(graph, recurrent_values,
    name .. "/recurrent_kernel", { dtype = dtype })
  local variables = { kernel, recurrent }
  local initializers = { kernel.initializer, recurrent.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ units }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
  end
  local state = tf.constant(graph, filled({ batch, units }, 0),
    name .. "/initial_state", dtype)
  local outputs = {}
  for step = 1, time do
    local input_step = tf.slice(graph, input, { 0, step - 1, 0 },
      { batch, 1, feature_dim }, name .. "/input_" .. step, dtype)
    input_step = tf.reshape(graph, input_step, { batch, feature_dim },
      name .. "/input_flat_" .. step, dtype)
    local candidate = tf.add(graph, tf.matmul(graph, input_step, kernel.read,
      name .. "/input_projection_" .. step, dtype), tf.matmul(graph, state,
      recurrent.read, name .. "/state_projection_" .. step, dtype),
      name .. "/candidate_sum_" .. step, dtype)
    if bias ~= nil then
      candidate = tf.add(graph, candidate, bias.read,
        name .. "/candidate_biased_" .. step, dtype)
    end
    if activation == "tanh" then
      candidate = tf.nn.tanh(graph, candidate, name .. "/candidate_" .. step,
        dtype)
    end
    state = tf.add(graph, tf.mul(graph, candidate,
      tf.constant(graph, leaky, name .. "/leaky_" .. step, dtype),
      name .. "/leaky_candidate_" .. step, dtype), tf.mul(graph, state,
      tf.constant(graph, 1 - leaky, name .. "/retain_" .. step, dtype),
      name .. "/retained_state_" .. step, dtype), name .. "/state_" .. step,
      dtype)
    outputs[step] = state
  end
  local output
  if options.return_sequences == true then
    output = tf.stack(graph, outputs, 1, name .. "/output", dtype)
  else
    output = state
  end
  return {
    output = output,
    kernel = kernel,
    recurrent_kernel = recurrent,
    bias = bias,
    variables = variables,
    initializers = initializers,
  }
end

Layers.ESN = Layers.esn

-- Multi-head scaled dot-product attention over rank-3 tensors.
function Layers.multi_head_attention(graph, query, key, value, options)
  options = options or {}
  local name = options.name or "multi_head_attention"
  local dtype = options.dtype or query.dtype or "float32"
  local query_shape = options.query_shape or options.input_shape or query.shape
  local key_shape = options.key_shape or query_shape
  local value_shape = options.value_shape or key_shape
  for _, shape in ipairs({ query_shape, key_shape, value_shape }) do
    if type(shape) ~= "table" or #shape ~= 3 then
      error(name .. " requires rank-3 query, key, and value shapes", 3)
    end
    for _, dimension in ipairs(shape) do
      if type(dimension) ~= "number" or dimension < 1 then
        error(name .. " requires static attention dimensions", 3)
      end
    end
  end
  local heads = options.num_heads or 1
  local key_dim = options.key_dim or query_shape[3]
  local value_dim = options.value_dim or key_dim
  for _, value_ in ipairs({ heads, key_dim, value_dim }) do
    if type(value_) ~= "number" or value_ % 1 ~= 0 or value_ < 1 then
      error(name .. " num_heads, key_dim, and value_dim must be positive integers",
        3)
    end
  end
  local use_bias = options.use_bias ~= false
  local batch, query_steps, query_dim = query_shape[1], query_shape[2],
    query_shape[3]
  local key_steps, key_input_dim = key_shape[2], key_shape[3]
  local value_steps, value_input_dim = value_shape[2], value_shape[3]
  local bound_q = 1 / math.sqrt(query_dim)
  local bound_k = 1 / math.sqrt(key_input_dim)
  local bound_v = 1 / math.sqrt(value_input_dim)
  local q_kernel = tf.variable(graph,
    random_array({ query_dim, heads * key_dim }, bound_q),
    name .. "/query_kernel", { dtype = dtype })
  local k_kernel = tf.variable(graph,
    random_array({ key_input_dim, heads * key_dim }, bound_k),
    name .. "/key_kernel", { dtype = dtype })
  local v_kernel = tf.variable(graph,
    random_array({ value_input_dim, heads * value_dim }, bound_v),
    name .. "/value_kernel", { dtype = dtype })
  local output_kernel = tf.variable(graph,
    random_array({ heads * value_dim, query_dim }, 1 / math.sqrt(heads *
      value_dim)), name .. "/output_kernel", { dtype = dtype })
  local variables = { q_kernel, k_kernel, v_kernel, output_kernel }
  local initializers = { q_kernel.initializer, k_kernel.initializer,
    v_kernel.initializer, output_kernel.initializer }
  local q_bias, k_bias, v_bias, output_bias
  if use_bias then
    q_bias = tf.variable(graph, filled({ heads * key_dim }, 0),
      name .. "/query_bias", { dtype = dtype })
    k_bias = tf.variable(graph, filled({ heads * key_dim }, 0),
      name .. "/key_bias", { dtype = dtype })
    v_bias = tf.variable(graph, filled({ heads * value_dim }, 0),
      name .. "/value_bias", { dtype = dtype })
    output_bias = tf.variable(graph, filled({ query_dim }, 0),
      name .. "/output_bias", { dtype = dtype })
    for _, variable in ipairs({ q_bias, k_bias, v_bias, output_bias }) do
      variables[#variables + 1] = variable
      initializers[#initializers + 1] = variable.initializer
    end
  end
  local function project(input, kernel, bias, steps, input_dim, output_dim,
      label)
    local flat = tf.reshape(graph, input, { -1, input_dim },
      name .. "/" .. label .. "_flat", dtype)
    local projected = tf.matmul(graph, flat, kernel.read,
      name .. "/" .. label .. "_projected", dtype)
    if bias ~= nil then
      projected = tf.add(graph, projected, bias.read,
        name .. "/" .. label .. "_biased", dtype)
    end
    projected = tf.reshape(graph, projected,
      { batch, steps, heads, output_dim }, name .. "/" .. label .. "_heads",
      dtype)
    return tf.transpose(graph, projected, { 0, 2, 1, 3 },
      name .. "/" .. label .. "_transposed", dtype)
  end
  local q = project(query, q_kernel, q_bias, query_steps, query_dim, key_dim,
    "query")
  local k = project(key, k_kernel, k_bias, key_steps, key_input_dim, key_dim,
    "key")
  local v = project(value, v_kernel, v_bias, value_steps, value_input_dim,
    value_dim, "value")
  local scores = tf.batch_matmul(graph, q, k, name .. "/scores", dtype,
    { adj_y = true })
  scores = tf.mul(graph, scores, tf.constant(graph,
    1 / math.sqrt(key_dim), name .. "/scale", dtype), name .. "/scaled_scores",
    dtype)
  local attention_mask = options.attention_mask or options.mask
  if attention_mask ~= nil then
    attention_mask = tf.cast(graph, attention_mask,
      attention_mask.dtype or dtype, dtype, name .. "/mask")
    if type(attention_mask.shape) == "table" and #attention_mask.shape == 3 then
      attention_mask = tf.expand_dims(graph, attention_mask, 1,
        name .. "/mask_expanded", dtype)
    end
    scores = tf.add(graph, scores, attention_mask, name .. "/masked_scores",
      dtype)
  end
  local attention = tf.nn.softmax(graph, scores, name .. "/attention", dtype)
  local context = tf.batch_matmul(graph, attention, v,
    name .. "/context_heads", dtype)
  context = tf.transpose(graph, context, { 0, 2, 1, 3 },
    name .. "/context_transposed", dtype)
  context = tf.reshape(graph, context, { batch, query_steps,
    heads * value_dim }, name .. "/context", dtype)
  local flat_context = tf.reshape(graph, context, { -1, heads * value_dim },
    name .. "/context_flat", dtype)
  local output = tf.matmul(graph, flat_context, output_kernel.read,
    name .. "/output_projected", dtype)
  if output_bias ~= nil then
    output = tf.add(graph, output, output_bias.read,
      name .. "/output_biased", dtype)
  end
  output = tf.reshape(graph, output, { batch, query_steps,
    query_dim }, name .. "/output", dtype)
  return {
    output = output,
    attention = attention,
    variables = variables,
    initializers = initializers,
    num_heads = heads,
    key_dim = key_dim,
    value_dim = value_dim,
  }
end

Layers.MultiHeadAttention = Layers.multi_head_attention

local function normalization_result(graph, input, epsilon, axes, name, dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local mean_square = tf.reduce_mean(graph, squared, axes,
    name .. "/mean_square", dtype, true)
  local scale = rsqrt(graph, tf.add(graph, mean_square,
    tf.constant(graph, epsilon, name .. "/epsilon", dtype),
    name .. "/denominator", dtype), name .. "/scale", dtype)
  return tf.mul(graph, input, scale, name .. "/output", dtype)
end

function Layers.rms_normalization(graph, input, options)
  options = options or {}
  local name = options.name or "rms_normalization"
  local dtype = options.dtype or input.dtype or "float32"
  local epsilon = options.epsilon or 1e-6
  local axis = options.axis or -1
  if type(axis) == "number" then axis = { axis } end
  if type(epsilon) ~= "number" or epsilon <= 0 then
    error(name .. " epsilon must be positive", 3)
  end
  return {
    output = normalization_result(graph, input, epsilon, axis, name, dtype),
    epsilon = epsilon,
    axis = axis,
  }
end

Layers.RMSNormalization = Layers.rms_normalization

function Layers.unit_normalization(graph, input, options)
  options = options or {}
  local name = options.name or "unit_normalization"
  local dtype = options.dtype or input.dtype or "float32"
  local epsilon = options.epsilon or 1e-12
  local axis = options.axis or -1
  if type(axis) == "number" then axis = { axis } end
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local norm = tf.sqrt(graph, tf.reduce_sum(graph, squared, axis,
    name .. "/norm_squared", dtype, true), name .. "/norm", dtype)
  norm = Ops.maximum(graph, norm, tf.constant(graph, epsilon,
    name .. "/epsilon", dtype), name .. "/safe_norm", dtype)
  return {
    output = tf.div(graph, input, norm, name .. "/output", dtype),
    epsilon = epsilon,
    axis = axis,
  }
end

Layers.UnitNormalization = Layers.unit_normalization

function Layers.standardize(graph, input, options)
  options = options or {}
  local name = options.name or "standardize"
  local dtype = options.dtype or input.dtype or "float32"
  local epsilon = options.epsilon or 1e-6
  local axis = options.axis or -1
  if type(axis) == "number" then axis = { axis } end
  local mean = tf.reduce_mean(graph, input, axis, name .. "/mean", dtype, true)
  local centered = tf.sub(graph, input, mean, name .. "/centered", dtype)
  local squared = tf.square(graph, centered, name .. "/squared", dtype)
  local variance = tf.reduce_mean(graph, squared, axis,
    name .. "/variance", dtype, true)
  local scale = rsqrt(graph, tf.add(graph, variance,
    tf.constant(graph, epsilon, name .. "/epsilon", dtype),
    name .. "/denominator", dtype), name .. "/scale", dtype)
  return {
    output = tf.mul(graph, centered, scale, name .. "/output", dtype),
    epsilon = epsilon,
    axis = axis,
  }
end

Layers.Standardize = Layers.standardize

function Layers.local_response_normalization(graph, input, options)
  options = options or {}
  local name = options.name or "local_response_normalization"
  local dtype = options.dtype or input.dtype or "float32"
  local desc = graph:new_operation("LRN", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int("depth_radius", options.depth_radius or 5)
  desc:set_float("bias", options.bias or 1)
  desc:set_float("alpha", options.alpha or 1)
  desc:set_float("beta", options.beta or 0.5)
  return desc:finish()
end

Layers.LocalResponseNormalization = Layers.local_response_normalization

local function stochastic_shape(input, options, name)
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape or a static input shape", 3)
  end
  for _, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension < 1 then
      error(name .. " requires static positive dimensions", 3)
    end
  end
  return shape
end

function Layers.gaussian_noise(graph, input, options)
  options = options or {}
  local name = options.name or "gaussian_noise"
  local dtype = options.dtype or input.dtype or "float32"
  local stddev = options.stddev or 0.1
  if type(stddev) ~= "number" or stddev < 0 or stddev == math.huge then
    error(name .. " stddev must be finite and non-negative", 3)
  end
  if options.training == false or stddev == 0 then return input end
  local shape = stochastic_shape(input, options, name)
  local noise = tf.random_normal(graph, shape, name .. "/noise", dtype,
    options.seed)
  noise = tf.mul(graph, noise, tf.constant(graph, stddev, name .. "/stddev",
    dtype), name .. "/scaled_noise", dtype)
  return tf.add(graph, input, noise, name .. "/output", dtype)
end

Layers.GaussianNoise = Layers.gaussian_noise

function Layers.gaussian_dropout(graph, input, options)
  options = options or {}
  local name = options.name or "gaussian_dropout"
  local dtype = options.dtype or input.dtype or "float32"
  local rate = options.rate or 0.1
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error(name .. " rate must be in [0, 1)", 3)
  end
  if options.training == false or rate == 0 then return input end
  local shape = stochastic_shape(input, options, name)
  local stddev = math.sqrt(rate / (1 - rate))
  local noise = tf.random_normal(graph, shape, name .. "/noise", dtype,
    options.seed)
  local factor = tf.add(graph, tf.constant(graph, 1, name .. "/one", dtype),
    tf.mul(graph, noise, tf.constant(graph, stddev, name .. "/stddev", dtype),
    name .. "/scaled_noise", dtype), name .. "/factor", dtype)
  return tf.mul(graph, input, factor, name .. "/output", dtype)
end

Layers.GaussianDropout = Layers.gaussian_dropout

function Layers.dropout(graph, input, options)
  options = options or {}
  local name = options.name or "dropout"
  local dtype = options.dtype or input.dtype or "float32"
  local rate = options.rate or 0.5
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error(name .. " rate must be in [0, 1)", 3)
  end
  if options.training == false or rate == 0 then return input end
  local shape = stochastic_shape(input, options, name)
  local noise = tf.random_uniform(graph, shape, name .. "/noise", dtype,
    options.seed)
  local keep = tf.greater_equal(graph, noise, tf.constant(graph, rate,
    name .. "/rate", dtype), name .. "/keep", dtype)
  local mask = tf.cast(graph, keep, "bool", dtype, name .. "/mask")
  mask = tf.mul(graph, mask, tf.constant(graph, 1 / (1 - rate),
    name .. "/scale", dtype), name .. "/scaled_mask", dtype)
  return tf.mul(graph, input, mask, name .. "/output", dtype)
end

Layers.Dropout = Layers.dropout

function Layers.activity_regularization(graph, input, options)
  options = options or {}
  local name = options.name or "activity_regularization"
  local dtype = options.dtype or input.dtype or "float32"
  local l1 = options.l1 or 0
  local l2 = options.l2 or 0
  if type(l1) ~= "number" or l1 < 0 or type(l2) ~= "number" or l2 < 0 then
    error(name .. " l1 and l2 must be non-negative", 3)
  end
  local absolute = tf.abs(graph, input, name .. "/absolute", dtype)
  local l1_loss = Ops.sum_all(graph, absolute, name .. "/l1_sum", dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local l2_loss = Ops.sum_all(graph, squared, name .. "/l2_sum", dtype)
  local regularization = tf.add(graph, tf.mul(graph, tf.constant(graph, l1,
    name .. "/l1", dtype), l1_loss, name .. "/l1_loss", dtype),
    tf.mul(graph, tf.constant(graph, l2, name .. "/l2", dtype), l2_loss,
      name .. "/l2_loss", dtype), name .. "/regularization_loss", dtype)
  return { output = input, regularization_loss = regularization }
end

Layers.ActivityRegularization = Layers.activity_regularization

function Layers.rescaling(graph, input, options)
  options = options or {}
  local name = options.name or "rescaling"
  local dtype = options.dtype or input.dtype or "float32"
  local scale = options.scale or 1
  local offset = options.offset or 0
  if type(scale) ~= "number" or type(offset) ~= "number" then
    error(name .. " scale and offset must be numbers", 3)
  end
  local scaled = tf.mul(graph, input, tf.constant(graph, scale,
    name .. "/scale", dtype), name .. "/scaled", dtype)
  return tf.add(graph, scaled, tf.constant(graph, offset, name .. "/offset",
    dtype), name .. "/output", dtype)
end

Layers.Rescaling = Layers.rescaling

local function pool_options(pool_size, options, name)
  local size = pool_size
  if type(size) == "number" then size = { size, size } end
  if type(size) ~= "table" or #size ~= 2 then
    error(name .. " requires pool_size = {height, width}", 3)
  end
  for _, value in ipairs(size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " pool dimensions must be positive integers", 3)
    end
  end
  local strides = options.strides or size
  if type(strides) == "number" then strides = { strides, strides } end
  if type(strides) ~= "table" or #strides ~= 2 then
    error(name .. " requires strides = {height, width}", 3)
  end
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  local op_format = data_format == "channels_first" and "NCHW" or "NHWC"
  local padding = string.upper(options.padding or "VALID")
  if padding ~= "VALID" and padding ~= "SAME" then
    error(name .. " padding must be VALID or SAME", 3)
  end
  local ksize = { 1, size[1], size[2], 1 }
  local stride_values = { 1, strides[1], strides[2], 1 }
  if data_format == "channels_first" then
    ksize = { 1, 1, size[1], size[2] }
    stride_values = { 1, 1, strides[1], strides[2] }
  end
  return ksize, stride_values, padding, op_format, data_format
end

local function pool_op(graph, input, op_type, pool_size, options)
  local name = options.name or (op_type == "MaxPool" and "max_pool2d" or
    "avg_pool2d")
  local dtype = options.dtype or input.dtype or "float32"
  local ksize, strides, padding, op_format = pool_options(pool_size, options,
    name)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("ksize", ksize)
  desc:set_int_list("strides", strides)
  desc:set_string("padding", padding)
  desc:set_string("data_format", op_format)
  return desc:finish()
end

function Layers.max_pool2d(graph, input, pool_size, options)
  return pool_op(graph, input, "MaxPool", pool_size, options or {})
end

Layers.MaxPool2D = Layers.max_pool2d

function Layers.avg_pool2d(graph, input, pool_size, options)
  return pool_op(graph, input, "AvgPool", pool_size, options or {})
end

Layers.AvgPool2D = Layers.avg_pool2d

local function global_pool(graph, input, reduction, options, name)
  options = options or {}
  local dtype = options.dtype or input.dtype or "float32"
  local data_format = options.data_format or "channels_last"
  if data_format ~= "channels_last" and data_format ~= "channels_first" then
    error(name .. " data_format must be channels_last or channels_first", 3)
  end
  local axes = data_format == "channels_first" and { 2, 3 } or { 1, 2 }
  if reduction == "mean" then
    return tf.reduce_mean(graph, input, axes, name, dtype, false)
  end
  return tf.reduce_max(graph, input, axes, name, dtype, false)
end

function Layers.global_avg_pool2d(graph, input, options)
  return global_pool(graph, input, "mean", options or {},
    (options and options.name) or "global_avg_pool2d")
end

Layers.GlobalAvgPool2D = Layers.global_avg_pool2d

function Layers.global_max_pool2d(graph, input, options)
  return global_pool(graph, input, "max", options or {},
    (options and options.name) or "global_max_pool2d")
end

Layers.GlobalMaxPool2D = Layers.global_max_pool2d

function Layers.flatten(graph, input, options)
  options = options or {}
  local name = options.name or "flatten"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape < 1 then
    error(name .. " requires a static input shape", 3)
  end
  local batch = shape[1]
  local features = 1
  for index = 2, #shape do features = features * shape[index] end
  if #shape == 1 then features = 1 end
  return tf.reshape(graph, input, { batch, features }, name, dtype)
end

Layers.Flatten = Layers.flatten

local function static_shape(input, options, name)
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires options.input_shape or a static input shape", 3)
  end
  for _, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension < 1 then
      error(name .. " requires static positive dimensions", 3)
    end
  end
  return shape
end

function Layers.permute(graph, input, dimensions, options)
  options = options or {}
  local name = options.name or "permute"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if type(dimensions) ~= "table" or #dimensions ~= #shape - 1 then
    error(name .. " requires one permutation entry per non-batch axis", 3)
  end
  local permutation = { 0 }
  local seen = {}
  for index, axis in ipairs(dimensions) do
    if type(axis) ~= "number" or axis % 1 ~= 0 or axis < 1 or
        axis > #shape - 1 or seen[axis] then
      error(name .. " permutation entries must be unique axes in 1..rank-1",
        3)
    end
    seen[axis] = true
    permutation[index + 1] = axis
  end
  return tf.transpose(graph, input, permutation, name, dtype)
end

Layers.Permute = Layers.permute

function Layers.repeat_vector(graph, input, repetitions, options)
  options = options or {}
  local name = options.name or "repeat_vector"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  if type(repetitions) ~= "number" or repetitions % 1 ~= 0 or
      repetitions < 1 then
    error(name .. " repetitions must be a positive integer", 3)
  end
  local expanded = tf.expand_dims(graph, input, 1, name .. "/expand", dtype)
  return tf.tile(graph, expanded, { 1, repetitions, 1 }, name, dtype)
end

Layers.RepeatVector = Layers.repeat_vector

function Layers.reshape(graph, input, target_shape, options)
  options = options or {}
  local name = options.name or "reshape_layer"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if type(target_shape) ~= "table" or #target_shape == 0 then
    error(name .. " requires a non-empty target shape", 3)
  end
  local output_shape = { shape[1] }
  for _, dimension in ipairs(target_shape) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 0 then
      error(name .. " target dimensions must be non-negative integers", 3)
    end
    output_shape[#output_shape + 1] = dimension
  end
  return tf.reshape(graph, input, output_shape, name, dtype)
end

Layers.Reshape = Layers.reshape

function Layers.up_sampling2d(graph, input, size, options)
  options = options or {}
  local name = options.name or "up_sampling2d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  local height, width = size, size
  if type(size) == "table" then height, width = size[1], size[2] end
  if type(height) ~= "number" or height % 1 ~= 0 or height < 1 or
      type(width) ~= "number" or width % 1 ~= 0 or width < 1 then
    error(name .. " size must be a positive integer or {height, width}", 3)
  end
  local desc = graph:new_operation("ResizeNearestNeighbor", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { shape[2] * height, shape[3] * width },
    name .. "/size", "int32"))
  desc:set_type("T", dtype)
  desc:set_bool("align_corners", false)
  desc:set_bool("half_pixel_centers", false)
  return desc:finish()
end

Layers.UpSampling2D = Layers.up_sampling2d

function Layers.zero_padding2d(graph, input, padding, options)
  options = options or {}
  local name = options.name or "zero_padding2d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  local top, bottom, left, right
  if type(padding) == "number" then
    top, bottom, left, right = padding, padding, padding, padding
  elseif type(padding) == "table" and #padding == 2 then
    top, bottom, left, right = padding[1], padding[1], padding[2], padding[2]
  elseif type(padding) == "table" and #padding == 4 then
    top, bottom, left, right = padding[1], padding[2], padding[3], padding[4]
  else
    error(name .. " padding must be a number, {height, width}, or " ..
      "{top, bottom, left, right}", 3)
  end
  for _, value in ipairs({ top, bottom, left, right }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error(name .. " padding values must be non-negative integers", 3)
    end
  end
  local paddings = { { 0, 0 }, { top, bottom }, { left, right }, { 0, 0 } }
  return tf.pad(graph, input, paddings, "CONSTANT", name, dtype)
end

Layers.ZeroPadding2D = Layers.zero_padding2d

local function merge_inputs(inputs, name)
  if type(inputs) ~= "table" or #inputs == 0 then
    error(name .. " requires a non-empty input list", 3)
  end
  for _, input in ipairs(inputs) do
    if type(input) ~= "table" then
      error(name .. " inputs must be tensors", 3)
    end
  end
  return inputs
end

local function merge_dtype(inputs, options)
  return options.dtype or inputs[1].dtype or "float32"
end

function Layers.add(graph, inputs, options)
  options = options or {}
  local name = options.name or "add"
  local dtype = merge_dtype(inputs, options)
  merge_inputs(inputs, name)
  local output = inputs[1]
  for index = 2, #inputs do
    output = tf.add(graph, output, inputs[index], name .. "/" .. index, dtype)
  end
  return output
end

Layers.Add = Layers.add

function Layers.subtract(graph, inputs, options)
  options = options or {}
  local name = options.name or "subtract"
  local dtype = merge_dtype(inputs, options)
  merge_inputs(inputs, name)
  if #inputs ~= 2 then
    error(name .. " requires exactly two inputs", 3)
  end
  return tf.sub(graph, inputs[1], inputs[2], name, dtype)
end

Layers.Subtract = Layers.subtract

function Layers.multiply(graph, inputs, options)
  options = options or {}
  local name = options.name or "multiply"
  local dtype = merge_dtype(inputs, options)
  merge_inputs(inputs, name)
  local output = inputs[1]
  for index = 2, #inputs do
    output = tf.mul(graph, output, inputs[index], name .. "/" .. index, dtype)
  end
  return output
end

Layers.Multiply = Layers.multiply

function Layers.average(graph, inputs, options)
  options = options or {}
  local name = options.name or "average"
  local dtype = merge_dtype(inputs, options)
  merge_inputs(inputs, name)
  local output = inputs[1]
  for index = 2, #inputs do
    output = tf.add(graph, output, inputs[index], name .. "/sum_" .. index,
      dtype)
  end
  return tf.div(graph, output, tf.constant(graph, #inputs, name .. "/count",
    dtype), name, dtype)
end

Layers.Average = Layers.average

function Layers.concatenate(graph, inputs, options)
  options = options or {}
  local name = options.name or "concatenate"
  local dtype = merge_dtype(inputs, options)
  merge_inputs(inputs, name)
  local axis = options.axis or -1
  if type(axis) ~= "number" or axis % 1 ~= 0 then
    error(name .. " axis must be an integer", 3)
  end
  return tf.concat(graph, inputs, axis, name, dtype)
end

Layers.Concatenate = Layers.concatenate

local function spatial_mask_shape(shape, rank, name)
  if type(shape) ~= "table" or #shape ~= rank + 2 then
    error(name .. " requires a rank-" .. (rank + 2) .. " input", 3)
  end
  local mask = { shape[1] }
  for _ = 1, rank do mask[#mask + 1] = 1 end
  mask[#mask + 1] = shape[#shape]
  return mask
end

function Layers.spatial_dropout(graph, input, options)
  options = options or {}
  local name = options.name or "spatial_dropout"
  local dtype = options.dtype or input.dtype or "float32"
  local rate = options.rate or 0.5
  local rank = options.rank or
    ((type(options.input_shape) == "table" and #options.input_shape - 2) or
      (type(input.shape) == "table" and #input.shape - 2) or 2)
  if rank ~= 1 and rank ~= 2 and rank ~= 3 then
    error(name .. " rank must be 1, 2, or 3", 3)
  end
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error(name .. " rate must be in [0, 1)", 3)
  end
  if options.training == false or rate == 0 then return input end
  local shape = stochastic_shape(input, options, name)
  local mask_shape = spatial_mask_shape(shape, rank, name)
  local noise = tf.random_uniform(graph, mask_shape, name .. "/noise", dtype,
    options.seed)
  local keep = tf.greater_equal(graph, noise, tf.constant(graph, rate,
    name .. "/rate", dtype), name .. "/keep", dtype)
  local mask = tf.cast(graph, keep, "bool", dtype, name .. "/mask")
  mask = tf.mul(graph, mask, tf.constant(graph, 1 / (1 - rate),
    name .. "/scale", dtype), name .. "/scaled_mask", dtype)
  return tf.mul(graph, input, mask, name .. "/output", dtype)
end

Layers.SpatialDropout = Layers.spatial_dropout

function Layers.spatial_dropout1d(graph, input, options)
  options = options or {}
  options.rank = 1
  options.name = options.name or "spatial_dropout1d"
  return Layers.spatial_dropout(graph, input, options)
end

Layers.SpatialDropout1D = Layers.spatial_dropout1d

function Layers.spatial_dropout2d(graph, input, options)
  options = options or {}
  options.rank = 2
  options.name = options.name or "spatial_dropout2d"
  return Layers.spatial_dropout(graph, input, options)
end

Layers.SpatialDropout2D = Layers.spatial_dropout2d

function Layers.spatial_dropout3d(graph, input, options)
  options = options or {}
  options.rank = 3
  options.name = options.name or "spatial_dropout3d"
  return Layers.spatial_dropout(graph, input, options)
end

Layers.SpatialDropout3D = Layers.spatial_dropout3d

function Layers.alpha_dropout(graph, input, options)
  options = options or {}
  local name = options.name or "alpha_dropout"
  local dtype = options.dtype or input.dtype or "float32"
  local rate = options.rate or 0.5
  if type(rate) ~= "number" or rate < 0 or rate >= 1 then
    error(name .. " rate must be in [0, 1)", 3)
  end
  if options.training == false or rate == 0 then return input end
  local shape = stochastic_shape(input, options, name)
  local alpha = 1.6732632423543772
  local scale = 1.0507009873554805
  local alpha_prime = -alpha * scale
  local keep_probability = 1 - rate
  local a = 1 / math.sqrt(keep_probability + alpha_prime * alpha_prime *
    keep_probability * (1 - keep_probability))
  local b = -a * alpha_prime * keep_probability
  local noise = tf.random_uniform(graph, shape, name .. "/noise", dtype,
    options.seed)
  local keep = tf.greater_equal(graph, noise, tf.constant(graph, rate,
    name .. "/rate", dtype), name .. "/keep", dtype)
  local selected = tf.where(graph, keep, input, tf.constant(graph, alpha_prime,
    name .. "/alpha_prime", dtype), name .. "/selected", dtype)
  selected = tf.add(graph, selected, tf.constant(graph, b, name .. "/b",
    dtype), name .. "/shifted", dtype)
  return tf.mul(graph, selected, tf.constant(graph, a, name .. "/a", dtype),
    name .. "/output", dtype)
end

Layers.AlphaDropout = Layers.alpha_dropout

function Layers.center_crop(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "center_crop"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  if type(height) ~= "number" or type(width) ~= "number" or
      height < 1 or width < 1 or height > shape[2] or width > shape[3] then
    error(name .. " crop size must fit inside the input", 3)
  end
  local offset_height = math.floor((shape[2] - height) / 2)
  local offset_width = math.floor((shape[3] - width) / 2)
  return Image.crop_to_bounding_box(graph, input, offset_height, offset_width,
    height, width, { name = name, input_shape = shape,
      dtype = options.dtype })
end

Layers.CenterCrop = Layers.center_crop

function Layers.random_crop(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "random_crop"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  return Image.random_crop(graph, input, { height, width },
    { name = name, input_shape = shape, seed = options.seed,
      seed2 = options.seed2, dtype = options.dtype })
end

Layers.RandomCrop = Layers.random_crop

function Layers.random_flip(graph, input, options)
  options = options or {}
  local name = options.name or "random_flip"
  local mode = options.mode or "horizontal"
  if options.training == false then return input end
  if mode == "horizontal" then
    return Image.random_flip_left_right(graph, input, { name = name,
      seed = options.seed, seed2 = options.seed2, training = true,
      dtype = options.dtype })
  elseif mode == "vertical" then
    return Image.random_flip_up_down(graph, input, { name = name,
      seed = options.seed, seed2 = options.seed2, training = true,
      dtype = options.dtype })
  end
  error(name .. " mode must be horizontal or vertical", 3)
end

Layers.RandomFlip = Layers.random_flip

function Layers.resizing(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "resizing"
  static_shape(input, options, name)
  return Image.bilinear_resize(graph, input, height, width, name,
    { align_corners = options.align_corners,
      half_pixel_centers = options.half_pixel_centers,
      dtype = options.dtype })
end

Layers.Resizing = Layers.resizing

function Layers.random_rotation(graph, input, options)
  options = options or {}
  local name = options.name or "random_rotation"
  return Image.random_rotate(graph, input, { input_shape = options.input_shape,
    min_angle = options.min_angle, max_angle = options.max_angle,
    interpolation = options.interpolation, fill_mode = options.fill_mode,
    fill_value = options.fill_value, seed = options.seed,
    seed2 = options.seed2, dtype = options.dtype, name = name })
end

Layers.RandomRotation = Layers.random_rotation

function Layers.random_brightness(graph, input, max_delta, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_brightness(graph, input, max_delta, options)
end

Layers.RandomBrightness = Layers.random_brightness

function Layers.random_contrast(graph, input, lower, upper, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_contrast(graph, input, lower, upper, options)
end

Layers.RandomContrast = Layers.random_contrast

function Layers.random_saturation(graph, input, lower, upper, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_saturation(graph, input, lower, upper, options)
end

Layers.RandomSaturation = Layers.random_saturation

function Layers.random_hue(graph, input, max_delta, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_hue(graph, input, max_delta, options)
end

Layers.RandomHue = Layers.random_hue

function Layers.crf(graph, input, units, options)
  options = options or {}
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error("crf requires a positive integer unit count", 3)
  end
  local shape = static_shape(input, options, options.name or "crf")
  if #shape ~= 3 then
    error("crf requires a rank-3 input shape", 3)
  end
  local batch, steps, features = shape[1], shape[2], shape[3]
  local name = options.name or "crf"
  local dtype = options.dtype or input.dtype or "float32"
  local bound = 1 / math.sqrt(features)
  local kernel = tf.variable(graph, random_array({ features, units }, bound),
    name .. "/kernel", { dtype = dtype })
  local chain = tf.variable(graph, random_array({ units, units },
    1 / math.sqrt(units)), name .. "/chain_kernel", { dtype = dtype })
  local variables = { kernel, chain }
  local initializers = { kernel.initializer, chain.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ units }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
  end
  local left, right
  if options.use_boundary ~= false then
    left = tf.variable(graph, filled({ units }, 0), name .. "/left_boundary",
      { dtype = dtype })
    right = tf.variable(graph, filled({ units }, 0),
      name .. "/right_boundary", { dtype = dtype })
    variables[#variables + 1] = left
    variables[#variables + 1] = right
    initializers[#initializers + 1] = left.initializer
    initializers[#initializers + 1] = right.initializer
  end
  local flat = tf.reshape(graph, input, { batch * steps, features },
    name .. "/flat", dtype)
  local projected = tf.matmul(graph, flat, kernel.read,
    name .. "/projected", dtype)
  if bias ~= nil then
    projected = tf.add(graph, projected, bias.read, name .. "/biased", dtype)
  end
  local potentials = tf.reshape(graph, projected, { batch, steps, units },
    name .. "/potentials", dtype)
  if left ~= nil then
    local left_values, right_values = {}, {}
    for step = 1, steps do
      left_values[step] = step == 1 and 1 or 0
      right_values[step] = step == steps and 1 or 0
    end
    local left_mask = tf.constant(graph, { left_values }, name .. "/left_mask",
      dtype)
    local right_mask = tf.constant(graph, { right_values },
      name .. "/right_mask", dtype)
    potentials = tf.add(graph, potentials, tf.mul(graph,
      tf.reshape(graph, left_mask, { 1, steps, 1 }, name .. "/left_reshaped",
        dtype), left.read, name .. "/left_energy", dtype),
      name .. "/left_potentials", dtype)
    potentials = tf.add(graph, potentials, tf.mul(graph,
      tf.reshape(graph, right_mask, { 1, steps, 1 },
        name .. "/right_reshaped", dtype), right.read,
      name .. "/right_energy", dtype), name .. "/right_potentials", dtype)
  end
  local lengths
  if options.mask ~= nil then
    lengths = tf.reduce_sum(graph, tf.cast(graph, options.mask,
      options.mask.dtype or "bool", "int32", name .. "/mask_int"), { 1 },
      name .. "/sequence_lengths", "int32", false)
  else
    local values = {}
    for index = 1, batch do values[index] = steps end
    lengths = tf.constant(graph, values, name .. "/sequence_lengths",
      "int32")
  end
  local decoded, score = Text.crf_decode(graph, potentials, chain.read,
    lengths, { name = name .. "/decode", input_shape = { batch, steps,
      units } })
  return {
    decoded = decoded,
    potentials = potentials,
    sequence_lengths = lengths,
    chain_kernel = chain,
    best_score = score,
    variables = variables,
    initializers = initializers,
  }
end

Layers.CRF = Layers.crf

function Layers.random_translation(graph, input, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_translate(graph, input, { input_shape = options.input_shape,
    max_dx = options.max_dx, max_dy = options.max_dy,
    interpolation = options.interpolation, fill_mode = options.fill_mode,
    fill_value = options.fill_value, seed = options.seed,
    seed2 = options.seed2, dtype = options.dtype,
    name = options.name or "random_translation" })
end

Layers.RandomTranslation = Layers.random_translation

function Layers.random_shear(graph, input, options)
  options = options or {}
  if options.training == false then return input end
  return Image.random_shear(graph, input, { input_shape = options.input_shape,
    max_shear = options.max_shear, axis = options.axis,
    interpolation = options.interpolation, fill_mode = options.fill_mode,
    fill_value = options.fill_value, seed = options.seed,
    seed2 = options.seed2, dtype = options.dtype,
    name = options.name or "random_shear" })
end

Layers.RandomShear = Layers.random_shear

function Layers.random_gamma(graph, input, options)
  options = options or {}
  return Image.random_gamma(graph, input, options)
end

Layers.RandomGamma = Layers.random_gamma

function Layers.random_invert(graph, input, options)
  options = options or {}
  return Image.random_invert(graph, input, options)
end

Layers.RandomInvert = Layers.random_invert

function Layers.random_solarize(graph, input, options)
  options = options or {}
  return Image.random_solarize(graph, input, options)
end

Layers.RandomSolarize = Layers.random_solarize

local function pool_1d(graph, input, op_type, pool_size, options)
  local name = options.name or (op_type == "MaxPool" and "max_pool1d" or
    "avg_pool1d")
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local size = pool_size
  if type(size) == "table" then size = size[1] end
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error(name .. " pool_size must be a positive integer", 3)
  end
  local stride = options.strides or size
  if type(stride) == "table" then stride = stride[1] end
  local padding = string.upper(options.padding or "VALID")
  if padding ~= "VALID" and padding ~= "SAME" then
    error(name .. " padding must be VALID or SAME", 3)
  end
  local expanded = tf.reshape(graph, input, { shape[1], 1, shape[2], shape[3] },
    name .. "/expanded", dtype)
  local desc = graph:new_operation(op_type, name .. "/pool")
  desc:add_input(expanded)
  desc:set_type("T", dtype)
  desc:set_int_list("ksize", { 1, 1, size, 1 })
  desc:set_int_list("strides", { 1, 1, stride, 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  local pooled = desc:finish()
  return tf.reshape(graph, pooled, { shape[1], -1, shape[3] }, name, dtype)
end

function Layers.max_pool1d(graph, input, pool_size, options)
  return pool_1d(graph, input, "MaxPool", pool_size, options or {})
end

Layers.MaxPool1D = Layers.max_pool1d

function Layers.avg_pool1d(graph, input, pool_size, options)
  return pool_1d(graph, input, "AvgPool", pool_size, options or {})
end

Layers.AvgPool1D = Layers.avg_pool1d

local function pool_3d(graph, input, op_type, pool_size, options)
  local name = options.name or (op_type == "MaxPool3D" and "max_pool3d" or
    "avg_pool3d")
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 5 then
    error(name .. " requires a rank-5 input", 3)
  end
  local size = pool_size
  if type(size) == "number" then size = { size, size, size } end
  if type(size) ~= "table" or #size ~= 3 then
    error(name .. " pool_size must be a number or {depth, height, width}", 3)
  end
  local stride = options.strides or size
  if type(stride) == "number" then stride = { stride, stride, stride } end
  if type(stride) ~= "table" or #stride ~= 3 then
    error(name .. " strides must be a number or {depth, height, width}", 3)
  end
  local padding = string.upper(options.padding or "VALID")
  if padding ~= "VALID" and padding ~= "SAME" then
    error(name .. " padding must be VALID or SAME", 3)
  end
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("ksize", { 1, size[1], size[2], size[3], 1 })
  desc:set_int_list("strides", { 1, stride[1], stride[2], stride[3], 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NDHWC")
  return desc:finish()
end

function Layers.max_pool3d(graph, input, pool_size, options)
  return pool_3d(graph, input, "MaxPool3D", pool_size, options or {})
end

Layers.MaxPool3D = Layers.max_pool3d

function Layers.avg_pool3d(graph, input, pool_size, options)
  return pool_3d(graph, input, "AvgPool3D", pool_size, options or {})
end

Layers.AvgPool3D = Layers.avg_pool3d

function Layers.global_avg_pool3d(graph, input, options)
  options = options or {}
  local name = options.name or "global_avg_pool3d"
  local dtype = options.dtype or input.dtype or "float32"
  return tf.reduce_mean(graph, input, { 1, 2, 3 }, name, dtype, false)
end

Layers.GlobalAvgPool3D = Layers.global_avg_pool3d

local function crop_pairs(value, rank, name)
  local pairs = {}
  if type(value) == "number" then
    for index = 1, rank do pairs[index] = { value, value } end
    return pairs
  end
  if type(value) ~= "table" or #value ~= rank then
    error(name .. " cropping must be a number or one entry per spatial axis", 3)
  end
  for index = 1, rank do
    local entry = value[index]
    if type(entry) == "number" then
      pairs[index] = { entry, entry }
    elseif type(entry) == "table" and #entry == 2 then
      pairs[index] = { entry[1], entry[2] }
    else
      error(name .. " cropping entries must be numbers or pairs", 3)
    end
    for _, amount in ipairs(pairs[index]) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error(name .. " cropping amounts must be non-negative integers", 3)
      end
    end
  end
  return pairs
end

local function crop_spatial(graph, input, cropping, rank, options)
  local name = options.name or "cropping"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= rank + 2 then
    error(name .. " requires a rank-" .. (rank + 2) .. " input", 3)
  end
  local pairs = crop_pairs(cropping, rank, name)
  local begin_values, size_values = { 0 }, { shape[1] }
  for axis = 1, rank do
    begin_values[#begin_values + 1] = pairs[axis][1]
    local size = shape[axis + 1] - pairs[axis][1] - pairs[axis][2]
    if size < 1 then
      error(name .. " cropping removes the entire spatial axis", 3)
    end
    size_values[#size_values + 1] = size
  end
  begin_values[#begin_values + 1] = 0
  size_values[#size_values + 1] = shape[#shape]
  return tf.slice(graph, input, begin_values, size_values, name, dtype)
end

function Layers.cropping1d(graph, input, cropping, options)
  options = options or {}
  options.name = options.name or "cropping1d"
  return crop_spatial(graph, input, cropping, 1, options)
end

Layers.Cropping1D = Layers.cropping1d

function Layers.cropping2d(graph, input, cropping, options)
  options = options or {}
  options.name = options.name or "cropping2d"
  return crop_spatial(graph, input, cropping, 2, options)
end

Layers.Cropping2D = Layers.cropping2d

function Layers.cropping3d(graph, input, cropping, options)
  options = options or {}
  options.name = options.name or "cropping3d"
  return crop_spatial(graph, input, cropping, 3, options)
end

Layers.Cropping3D = Layers.cropping3d

local function padding_pairs(value, rank, name)
  local pairs = {}
  if type(value) == "number" then
    for index = 1, rank do pairs[index] = { value, value } end
    return pairs
  end
  if type(value) ~= "table" or #value ~= rank then
    error(name .. " padding must be a number or one entry per spatial axis", 3)
  end
  for index = 1, rank do
    local entry = value[index]
    if type(entry) == "number" then
      pairs[index] = { entry, entry }
    elseif type(entry) == "table" and #entry == 2 then
      pairs[index] = { entry[1], entry[2] }
    else
      error(name .. " padding entries must be numbers or pairs", 3)
    end
    for _, amount in ipairs(pairs[index]) do
      if type(amount) ~= "number" or amount % 1 ~= 0 or amount < 0 then
        error(name .. " padding amounts must be non-negative integers", 3)
      end
    end
  end
  return pairs
end

local function pad_spatial(graph, input, padding, rank, options)
  local name = options.name or "zero_padding"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= rank + 2 then
    error(name .. " requires a rank-" .. (rank + 2) .. " input", 3)
  end
  local pairs = padding_pairs(padding, rank, name)
  local paddings = { { 0, 0 } }
  for axis = 1, rank do paddings[#paddings + 1] = pairs[axis] end
  paddings[#paddings + 1] = { 0, 0 }
  return tf.pad(graph, input, paddings, "CONSTANT", name, dtype)
end

function Layers.zero_padding1d(graph, input, padding, options)
  options = options or {}
  options.name = options.name or "zero_padding1d"
  return pad_spatial(graph, input, padding, 1, options)
end

Layers.ZeroPadding1D = Layers.zero_padding1d

function Layers.zero_padding3d(graph, input, padding, options)
  options = options or {}
  options.name = options.name or "zero_padding3d"
  return pad_spatial(graph, input, padding, 3, options)
end

Layers.ZeroPadding3D = Layers.zero_padding3d

local function global_axes(rank, name)
  if rank == 3 then return { 1 } end
  if rank == 4 then return { 1, 2 } end
  if rank == 5 then return { 1, 2, 3 } end
  error(name .. " supports rank-3, rank-4, or rank-5 inputs", 3)
end

local function global_pool_ranked(graph, input, reduction, options, name)
  local shape = static_shape(input, options, name)
  local axes = global_axes(#shape, name)
  if reduction == "mean" then
    return tf.reduce_mean(graph, input, axes, name, options.dtype or
      input.dtype or "float32", false)
  end
  return tf.reduce_max(graph, input, axes, name, options.dtype or
    input.dtype or "float32", false)
end

function Layers.global_avg_pool1d(graph, input, options)
  options = options or {}
  options.name = options.name or "global_avg_pool1d"
  return global_pool_ranked(graph, input, "mean", options, options.name)
end

Layers.GlobalAvgPool1D = Layers.global_avg_pool1d

function Layers.global_max_pool1d(graph, input, options)
  options = options or {}
  options.name = options.name or "global_max_pool1d"
  return global_pool_ranked(graph, input, "max", options, options.name)
end

Layers.GlobalMaxPool1D = Layers.global_max_pool1d

function Layers.global_max_pool3d(graph, input, options)
  options = options or {}
  options.name = options.name or "global_max_pool3d"
  return global_pool_ranked(graph, input, "max", options, options.name)
end

Layers.GlobalMaxPool3D = Layers.global_max_pool3d

function Layers.global_avg_pool(graph, input, options)
  options = options or {}
  options.name = options.name or "global_avg_pool"
  return global_pool_ranked(graph, input, "mean", options, options.name)
end

Layers.GlobalAvgPool = Layers.global_avg_pool

function Layers.global_max_pool(graph, input, options)
  options = options or {}
  options.name = options.name or "global_max_pool"
  return global_pool_ranked(graph, input, "max", options, options.name)
end

Layers.GlobalMaxPool = Layers.global_max_pool

local function activation_output(graph, input, activation, name, dtype)
  if activation == nil or activation == "linear" then return input end
  local Activations = require("tensorflow_addons.activations")
  if activation == "gelu" then
    return Activations.gelu(graph, input, name, dtype)
  elseif activation == "swish" then
    return Activations.swish(graph, input, name, dtype)
  elseif activation == "mish" then
    return Activations.mish(graph, input, name, dtype)
  elseif activation == "relu" then
    return tf.nn.relu(graph, input, name, dtype)
  elseif activation == "sigmoid" then
    return tf.nn.sigmoid(graph, input, name, dtype)
  elseif activation == "tanh" then
    return tf.nn.tanh(graph, input, name, dtype)
  end
  error(name .. " unsupported activation " .. tostring(activation), 3)
end

function Layers.dense(graph, input, units, options)
  options = options or {}
  local name = options.name or "dense"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error(name .. " units must be a positive integer", 3)
  end
  local bound = 1 / math.sqrt(shape[2])
  local kernel = tf.variable(graph, random_array({ shape[2], units }, bound),
    name .. "/kernel", { dtype = dtype })
  local variables = { kernel }
  local initializers = { kernel.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ units }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
  end
  local output = tf.matmul(graph, input, kernel.read, name .. "/projected",
    dtype)
  if bias ~= nil then
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = kernel, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Dense = Layers.dense

function Layers.embedding(graph, input, input_dim, output_dim, options)
  options = options or {}
  local name = options.name or "embedding"
  local dtype = options.dtype or "float32"
  if type(input_dim) ~= "number" or input_dim % 1 ~= 0 or input_dim < 1 or
      type(output_dim) ~= "number" or output_dim % 1 ~= 0 or output_dim < 1 then
    error(name .. " requires positive integer dimensions", 3)
  end
  local bound = 1 / math.sqrt(output_dim)
  local weight = tf.variable(graph, random_array({ input_dim, output_dim },
    bound), name .. "/embeddings", { dtype = dtype })
  local ids = tf.cast(graph, input, input.dtype or "int32", "int32",
    name .. "/ids")
  local output = tf.gather(graph, weight.read, ids, 0, name .. "/output", dtype,
    "int32")
  return { output = output, embeddings = weight, variables = { weight },
    initializers = { weight.initializer } }
end

Layers.Embedding = Layers.embedding

function Layers.activation(graph, input, options)
  options = options or {}
  local name = options.name or "activation"
  local dtype = options.dtype or input.dtype or "float32"
  local activation = options.activation or "linear"
  return activation_output(graph, input, activation, name, dtype)
end

Layers.Activation = Layers.activation

function Layers.softmax(graph, input, options)
  options = options or {}
  local name = options.name or "softmax"
  local dtype = options.dtype or input.dtype or "float32"
  return tf.nn.softmax(graph, input, name, dtype)
end

Layers.Softmax = Layers.softmax

function Layers.batch_normalization(graph, input, options)
  options = options or {}
  local name = options.name or "batch_normalization"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape < 2 then
    error(name .. " requires rank >= 2", 3)
  end
  local channels = shape[#shape]
  local axes = {}
  for axis = 0, #shape - 2 do axes[#axes + 1] = axis end
  local gamma = tf.variable(graph, filled({ channels }, 1),
    name .. "/gamma", { dtype = dtype })
  local beta = tf.variable(graph, filled({ channels }, 0),
    name .. "/beta", { dtype = dtype })
  local moving_mean = tf.variable(graph, filled({ channels }, 0),
    name .. "/moving_mean", { dtype = dtype })
  local moving_variance = tf.variable(graph, filled({ channels }, 1),
    name .. "/moving_variance", { dtype = dtype })
  local variables = { gamma, beta, moving_mean, moving_variance }
  local initializers = { gamma.initializer, beta.initializer,
    moving_mean.initializer, moving_variance.initializer }
  local epsilon = options.epsilon or 1e-5
  local mean, variance
  if options.training == false then
    mean = moving_mean.read
    variance = moving_variance.read
  else
    mean = tf.reduce_mean(graph, input, axes, name .. "/batch_mean", dtype,
      true)
    local centered = tf.sub(graph, input, mean, name .. "/centered", dtype)
    variance = tf.reduce_mean(graph, tf.square(graph, centered,
      name .. "/squared", dtype), axes, name .. "/batch_variance", dtype, true)
  end
  local denominator = tf.sqrt(graph, tf.add(graph, variance,
    tf.constant(graph, epsilon, name .. "/epsilon", dtype),
    name .. "/variance_epsilon", dtype), name .. "/standard_deviation", dtype)
  local normalized = tf.div(graph, tf.sub(graph, input, mean,
    name .. "/normalized_difference", dtype), denominator,
    name .. "/normalized", dtype)
  local output = tf.add(graph, tf.mul(graph, normalized, gamma.read,
    name .. "/scaled", dtype), beta.read, name .. "/output", dtype)
  local updates = {}
  if options.training ~= false then
    local decay = options.momentum or 0.99
    local batch_mean = tf.reduce_mean(graph, input, axes,
      name .. "/moving_mean_value", dtype, false)
    local batch_variance = tf.reduce_mean(graph, tf.square(graph, tf.sub(graph,
      input, mean, name .. "/moving_centered", dtype),
      name .. "/moving_squared", dtype), axes,
      name .. "/moving_variance_value", dtype, false)
    updates[1] = assign(graph, moving_mean.ref, tf.add(graph,
      tf.mul(graph, moving_mean.read, tf.constant(graph, decay,
        name .. "/decay", dtype), name .. "/mean_decay", dtype),
      tf.mul(graph, batch_mean, tf.constant(graph, 1 - decay,
        name .. "/one_minus_decay", dtype), name .. "/mean_value", dtype),
      name .. "/mean_update", dtype), name .. "/mean_update_op", dtype)
    updates[2] = assign(graph, moving_variance.ref, tf.add(graph,
      tf.mul(graph, moving_variance.read, tf.constant(graph, decay,
        name .. "/variance_decay", dtype), name .. "/variance_decay_value",
      dtype), tf.mul(graph, batch_variance, tf.constant(graph, 1 - decay,
        name .. "/variance_one_minus_decay", dtype),
      name .. "/variance_value", dtype), name .. "/variance_update", dtype),
      name .. "/variance_update_op", dtype)
  end
  return { output = output, variables = variables,
    initializers = initializers, updates = updates }
end

Layers.BatchNormalization = Layers.batch_normalization

local function conv_padding(value, name)
  local padding = string.upper(value or "VALID")
  if padding ~= "VALID" and padding ~= "SAME" then
    error(name .. " padding must be VALID or SAME", 3)
  end
  return padding
end

local function conv_strides(value, name)
  local strides = value or { 1, 1 }
  if type(strides) == "number" then strides = { strides, strides } end
  if type(strides) ~= "table" or #strides ~= 2 then
    error(name .. " strides must be a number or {height, width}", 3)
  end
  for _, stride in ipairs(strides) do
    if type(stride) ~= "number" or stride % 1 ~= 0 or stride < 1 then
      error(name .. " strides must be positive integers", 3)
    end
  end
  return strides
end

local function kernel_size(value, name)
  local size = value
  if type(size) == "number" then size = { size, size } end
  if type(size) ~= "table" or #size ~= 2 then
    error(name .. " kernel_size must be a number or {height, width}", 3)
  end
  for _, dimension in ipairs(size) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error(name .. " kernel dimensions must be positive integers", 3)
    end
  end
  return size
end

function Layers.conv2d(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv2d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  kernel = kernel_size(kernel, name)
  local strides = conv_strides(options.strides, name)
  local padding = conv_padding(options.padding, name)
  local channels = shape[4]
  local bound = math.sqrt(6 / (kernel[1] * kernel[2] * channels + filters))
  local weights = tf.variable(graph, random_array({ kernel[1], kernel[2],
    channels, filters }, bound), name .. "/kernel", { dtype = dtype })
  local variables = { weights }
  local initializers = { weights.initializer }
  local desc = graph:new_operation("Conv2D", name .. "/convolution")
  desc:add_input(input)
  desc:add_input(weights.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, strides[1], strides[2], 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = desc:finish()
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv2D = Layers.conv2d

function Layers.depthwise_conv2d(graph, input, depth_multiplier, kernel, options)
  options = options or {}
  local name = options.name or "depthwise_conv2d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  if type(depth_multiplier) ~= "number" or depth_multiplier % 1 ~= 0 or
      depth_multiplier < 1 then
    error(name .. " depth_multiplier must be a positive integer", 3)
  end
  kernel = kernel_size(kernel, name)
  local channels = shape[4]
  local bound = 1 / math.sqrt(kernel[1] * kernel[2] * channels)
  local weights = tf.variable(graph, random_array({ kernel[1], kernel[2],
    channels, depth_multiplier }, bound), name .. "/depthwise_kernel",
    { dtype = dtype })
  local variables = { weights }
  local initializers = { weights.initializer }
  local desc = graph:new_operation("DepthwiseConv2dNative", name .. "/convolution")
  desc:add_input(input)
  desc:add_input(weights.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, conv_strides(options.strides, name)[1],
    conv_strides(options.strides, name)[2], 1 })
  desc:set_string("padding", conv_padding(options.padding, name))
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = desc:finish()
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ channels * depth_multiplier }, 0),
      name .. "/bias", { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, depthwise_kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.DepthwiseConv2D = Layers.depthwise_conv2d

function Layers.separable_conv2d(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "separable_conv2d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  kernel = kernel_size(kernel, name)
  local channels = shape[4]
  local multiplier = options.depth_multiplier or 1
  local depth = tf.variable(graph, random_array({ kernel[1], kernel[2],
    channels, multiplier }, 1 / math.sqrt(kernel[1] * kernel[2] * channels)),
    name .. "/depthwise_kernel", { dtype = dtype })
  local point = tf.variable(graph, random_array({ 1, 1, channels * multiplier,
    filters }, math.sqrt(6 / (channels * multiplier + filters))),
    name .. "/pointwise_kernel", { dtype = dtype })
  local variables = { depth, point }
  local initializers = { depth.initializer, point.initializer }
  local first = graph:new_operation("DepthwiseConv2dNative",
    name .. "/depthwise")
  first:add_input(input)
  first:add_input(depth.read)
  first:set_type("T", dtype)
  first:set_int_list("strides", { 1, conv_strides(options.strides, name)[1],
    conv_strides(options.strides, name)[2], 1 })
  first:set_string("padding", conv_padding(options.padding, name))
  first:set_string("data_format", "NHWC")
  first:set_int_list("dilations", { 1, 1, 1, 1 })
  local intermediate = first:finish()
  local second = graph:new_operation("Conv2D", name .. "/pointwise")
  second:add_input(intermediate)
  second:add_input(point.read)
  second:set_type("T", dtype)
  second:set_int_list("strides", { 1, 1, 1, 1 })
  second:set_string("padding", "VALID")
  second:set_string("data_format", "NHWC")
  second:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = second:finish()
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, depthwise_kernel = depth, pointwise_kernel = point,
    bias = bias, variables = variables, initializers = initializers }
end

Layers.SeparableConv2D = Layers.separable_conv2d

function Layers.conv2d_transpose(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv2d_transpose"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 4 then
    error(name .. " requires a rank-4 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  kernel = kernel_size(kernel, name)
  local strides = conv_strides(options.strides, name)
  local padding = conv_padding(options.padding, name)
  local output_height = padding == "SAME" and shape[2] * strides[1] or
    (shape[2] - 1) * strides[1] + kernel[1]
  local output_width = padding == "SAME" and shape[3] * strides[2] or
    (shape[3] - 1) * strides[2] + kernel[2]
  local weights = tf.variable(graph, random_array({ kernel[1], kernel[2],
    filters, shape[4] }, 1 / math.sqrt(kernel[1] * kernel[2] * shape[4])),
    name .. "/kernel", { dtype = dtype })
  local desc = graph:new_operation("Conv2DBackpropInput",
    name .. "/transposed_convolution")
  desc:add_input(tf.constant(graph, { shape[1], output_height, output_width,
    filters }, name .. "/output_shape", "int32"))
  desc:add_input(weights.read)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, strides[1], strides[2], 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = desc:finish()
  local variables = { weights }
  local initializers = { weights.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv2DTranspose = Layers.conv2d_transpose

function Layers.conv1d(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv1d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  if type(kernel) ~= "number" or kernel % 1 ~= 0 or kernel < 1 then
    error(name .. " kernel_size must be a positive integer", 3)
  end
  local stride = options.strides or 1
  if type(stride) ~= "number" or stride % 1 ~= 0 or stride < 1 then
    error(name .. " strides must be a positive integer", 3)
  end
  local padding = conv_padding(options.padding, name)
  local channels = shape[3]
  local weights = tf.variable(graph, random_array({ 1, kernel, channels,
    filters }, math.sqrt(6 / (kernel * channels + filters))),
    name .. "/kernel", { dtype = dtype })
  local variables = { weights }
  local initializers = { weights.initializer }
  local expanded = tf.reshape(graph, input, { shape[1], 1, shape[2],
    shape[3] }, name .. "/expanded", dtype)
  local desc = graph:new_operation("Conv2D", name .. "/convolution")
  desc:add_input(expanded)
  desc:add_input(weights.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, stride, 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = desc:finish()
  output = tf.reshape(graph, output, { shape[1], -1, filters },
    name .. "/output", dtype)
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv1D = Layers.conv1d

local function spatial3(value, name, label)
  local size = value
  if type(size) == "number" then size = { size, size, size } end
  if type(size) ~= "table" or #size ~= 3 then
    error(name .. " " .. label .. " must be a number or three dimensions", 3)
  end
  for _, dimension in ipairs(size) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error(name .. " " .. label .. " values must be positive integers", 3)
    end
  end
  return size
end

function Layers.conv3d(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv3d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 5 then
    error(name .. " requires a rank-5 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  kernel = spatial3(kernel, name, "kernel_size")
  local strides = spatial3(options.strides or 1, name, "strides")
  local padding = conv_padding(options.padding, name)
  local channels = shape[5]
  local weights = tf.variable(graph, random_array({ kernel[1], kernel[2],
    kernel[3], channels, filters }, math.sqrt(6 /
    (kernel[1] * kernel[2] * kernel[3] * channels + filters))),
    name .. "/kernel", { dtype = dtype })
  local variables = { weights }
  local initializers = { weights.initializer }
  local desc = graph:new_operation("Conv3D", name .. "/convolution")
  desc:add_input(input)
  desc:add_input(weights.read)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, strides[1], strides[2], strides[3], 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NDHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1, 1 })
  local output = desc:finish()
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv3D = Layers.conv3d

function Layers.conv1d_transpose(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv1d_transpose"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 or
      type(kernel) ~= "number" or kernel % 1 ~= 0 or kernel < 1 then
    error(name .. " requires positive filter and kernel sizes", 3)
  end
  local stride = options.strides or 1
  if type(stride) ~= "number" or stride % 1 ~= 0 or stride < 1 then
    error(name .. " strides must be a positive integer", 3)
  end
  local padding = conv_padding(options.padding, name)
  local output_steps = padding == "SAME" and shape[2] * stride or
    (shape[2] - 1) * stride + kernel
  local weights = tf.variable(graph, random_array({ 1, kernel, filters,
    shape[3] }, 1 / math.sqrt(kernel * shape[3])), name .. "/kernel",
    { dtype = dtype })
  local expanded = tf.reshape(graph, input, { shape[1], 1, shape[2], shape[3] },
    name .. "/expanded", dtype)
  local desc = graph:new_operation("Conv2DBackpropInput",
    name .. "/transposed_convolution")
  desc:add_input(tf.constant(graph, { shape[1], 1, output_steps, filters },
    name .. "/output_shape", "int32"))
  desc:add_input(weights.read)
  desc:add_input(expanded)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, stride, 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  local output = desc:finish()
  output = tf.reshape(graph, output, { shape[1], -1, filters },
    name .. "/output", dtype)
  local variables = { weights }
  local initializers = { weights.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv1DTranspose = Layers.conv1d_transpose

function Layers.conv3d_transpose(graph, input, filters, kernel, options)
  options = options or {}
  local name = options.name or "conv3d_transpose"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 5 then
    error(name .. " requires a rank-5 input", 3)
  end
  if type(filters) ~= "number" or filters % 1 ~= 0 or filters < 1 then
    error(name .. " filters must be a positive integer", 3)
  end
  kernel = spatial3(kernel, name, "kernel_size")
  local strides = spatial3(options.strides or 1, name, "strides")
  local padding = conv_padding(options.padding, name)
  local output_shape = { shape[1] }
  for axis = 1, 3 do
    local dimension = shape[axis + 1]
    output_shape[axis + 1] = padding == "SAME" and dimension * strides[axis] or
      (dimension - 1) * strides[axis] + kernel[axis]
  end
  output_shape[5] = filters
  local weights = tf.variable(graph, random_array({ kernel[1], kernel[2],
    kernel[3], filters, shape[5] }, 1 / math.sqrt(kernel[1] * kernel[2] *
    kernel[3] * shape[5])), name .. "/kernel", { dtype = dtype })
  local desc = graph:new_operation("Conv3DBackpropInputV2",
    name .. "/transposed_convolution")
  desc:add_input(tf.constant(graph, output_shape, name .. "/output_shape",
    "int32"))
  desc:add_input(weights.read)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, strides[1], strides[2], strides[3], 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NDHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1, 1 })
  local output = desc:finish()
  local variables = { weights }
  local initializers = { weights.initializer }
  local bias
  if options.use_bias ~= false then
    bias = tf.variable(graph, filled({ filters }, 0), name .. "/bias",
      { dtype = dtype })
    variables[#variables + 1] = bias
    initializers[#initializers + 1] = bias.initializer
    output = tf.add(graph, output, bias.read, name .. "/biased", dtype)
  end
  output = activation_output(graph, output, options.activation,
    name .. "/activation", dtype)
  return { output = output, kernel = weights, bias = bias,
    variables = variables, initializers = initializers }
end

Layers.Conv3DTranspose = Layers.conv3d_transpose

function Layers.up_sampling1d(graph, input, size, options)
  options = options or {}
  local name = options.name or "up_sampling1d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error(name .. " size must be a positive integer", 3)
  end
  local expanded = tf.expand_dims(graph, input, 2, name .. "/expanded", dtype)
  local repeated = tf.tile(graph, expanded, { 1, 1, size, 1 },
    name .. "/repeated", dtype)
  return tf.reshape(graph, repeated, { shape[1], shape[2] * size, shape[3] },
    name .. "/output", dtype)
end

Layers.UpSampling1D = Layers.up_sampling1d

function Layers.up_sampling3d(graph, input, size, options)
  options = options or {}
  local name = options.name or "up_sampling3d"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 5 then
    error(name .. " requires a rank-5 input", 3)
  end
  local dimensions = spatial3(size, name, "size")
  local depth = tf.expand_dims(graph, input, 2, name .. "/depth_expanded",
    dtype)
  depth = tf.tile(graph, depth, { 1, 1, dimensions[1], 1, 1, 1 },
    name .. "/depth_repeated", dtype)
  depth = tf.reshape(graph, depth, { shape[1], shape[2] * dimensions[1],
    shape[3], shape[4], shape[5] }, name .. "/depth", dtype)
  local height = tf.expand_dims(graph, depth, 2, name .. "/height_expanded",
    dtype)
  height = tf.tile(graph, height, { 1, 1, dimensions[2], 1, 1, 1 },
    name .. "/height_repeated", dtype)
  height = tf.reshape(graph, height, { shape[1], shape[2] * dimensions[1],
    shape[3] * dimensions[2], shape[4], shape[5] }, name .. "/height", dtype)
  local width = tf.expand_dims(graph, height, 3, name .. "/width_expanded",
    dtype)
  width = tf.tile(graph, width, { 1, 1, 1, dimensions[3], 1, 1 },
    name .. "/width_repeated", dtype)
  return tf.reshape(graph, width, { shape[1], shape[2] * dimensions[1],
    shape[3] * dimensions[2], shape[4] * dimensions[3], shape[5] },
    name .. "/output", dtype)
end

Layers.UpSampling3D = Layers.up_sampling3d

local function batch_matmul(graph, first, second, name, dtype)
  local desc = graph:new_operation("BatchMatMulV2", name)
  desc:add_input(first)
  desc:add_input(second)
  desc:set_type("T", dtype)
  desc:set_bool("adj_x", false)
  desc:set_bool("adj_y", false)
  return desc:finish()
end

local function attention_softmax(graph, scores, options, name, dtype)
  local mask = options.mask or options.attention_mask
  if mask ~= nil then
    mask = tf.cast(graph, mask, mask.dtype or dtype, dtype, name .. "/mask")
    scores = tf.add(graph, scores, mask, name .. "/masked_scores", dtype)
  end
  return tf.nn.softmax(graph, scores, name .. "/weights", dtype)
end

local function attention_output(graph, weights, value, name, dtype)
  return batch_matmul(graph, weights, value, name .. "/output", dtype)
end

function Layers.scaled_dot_product_attention(graph, query, key, value, options)
  options = options or {}
  local name = options.name or "scaled_dot_product_attention"
  local dtype = options.dtype or query.dtype or "float32"
  local query_shape = static_shape(query, options, name)
  if #query_shape ~= 3 then
    error(name .. " requires rank-3 query/key/value inputs", 3)
  end
  local key_transposed = tf.transpose(graph, key, { 0, 2, 1 },
    name .. "/key_transposed", dtype)
  local scores = batch_matmul(graph, query, key_transposed,
    name .. "/scores", dtype)
  local scale = tf.constant(graph, 1 / math.sqrt(query_shape[3]),
    name .. "/scale", dtype)
  scores = tf.mul(graph, scores, scale, name .. "/scaled_scores", dtype)
  local weights = attention_softmax(graph, scores, options, name, dtype)
  return { output = attention_output(graph, weights, value, name, dtype),
    weights = weights, scores = scores }
end

Layers.ScaledDotProductAttention = Layers.scaled_dot_product_attention

function Layers.dot_product_attention(graph, query, key, value, options)
  options = options or {}
  local name = options.name or "dot_product_attention"
  local dtype = options.dtype or query.dtype or "float32"
  local query_shape = static_shape(query, options, name)
  if #query_shape ~= 3 then
    error(name .. " requires rank-3 query/key/value inputs", 3)
  end
  local key_transposed = tf.transpose(graph, key, { 0, 2, 1 },
    name .. "/key_transposed", dtype)
  local scores = batch_matmul(graph, query, key_transposed,
    name .. "/scores", dtype)
  local weights = attention_softmax(graph, scores, options, name, dtype)
  return { output = attention_output(graph, weights, value, name, dtype),
    weights = weights, scores = scores }
end

Layers.DotProductAttention = Layers.dot_product_attention

function Layers.additive_attention(graph, query, key, value, options)
  options = options or {}
  local name = options.name or "additive_attention"
  local dtype = options.dtype or query.dtype or "float32"
  local query_shape = static_shape(query, options, name)
  if #query_shape ~= 3 then
    error(name .. " requires rank-3 query/key/value inputs", 3)
  end
  local query_expanded = tf.expand_dims(graph, query, 2,
    name .. "/query_expanded", dtype)
  local key_expanded = tf.expand_dims(graph, key, 1, name .. "/key_expanded",
    dtype)
  local combined = tf.nn.tanh(graph, tf.add(graph, query_expanded,
    key_expanded, name .. "/combined", dtype), name .. "/activated", dtype)
  local scores = tf.reduce_sum(graph, combined, { 3 }, name .. "/scores",
    dtype, false)
  local weights = attention_softmax(graph, scores, options, name, dtype)
  return { output = attention_output(graph, weights, value, name, dtype),
    weights = weights, scores = scores }
end

Layers.AdditiveAttention = Layers.additive_attention

function Layers.attention(graph, query, key, value, options)
  options = options or {}
  local kind = options.type or options.attention_type or "scaled_dot_product"
  if kind == "scaled_dot_product" or kind == "scaled" then
    return Layers.scaled_dot_product_attention(graph, query, key, value,
      options)
  elseif kind == "dot_product" or kind == "dot" then
    return Layers.dot_product_attention(graph, query, key, value, options)
  elseif kind == "additive" or kind == "bahdanau" then
    return Layers.additive_attention(graph, query, key, value, options)
  end
  error((options.name or "attention") .. " unsupported attention type " ..
    tostring(kind), 3)
end

Layers.Attention = Layers.attention

function Layers.causal_mask(graph, size, options)
  options = options or {}
  local name = options.name or "causal_mask"
  local dtype = options.dtype or "float32"
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error(name .. " size must be a positive integer", 3)
  end
  local mask = {}
  for row = 1, size do
    mask[row] = {}
    for column = 1, size do
      mask[row][column] = column <= row and 0 or -1e9
    end
  end
  return tf.constant(graph, { mask }, name .. "/mask", dtype)
end

Layers.CausalMask = Layers.causal_mask

function Layers.sinusoidal_positional_encoding(graph, length, dimensions,
    options)
  options = options or {}
  local name = options.name or "sinusoidal_positional_encoding"
  local dtype = options.dtype or "float32"
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 or
      type(dimensions) ~= "number" or dimensions % 1 ~= 0 or dimensions < 1 then
    error(name .. " requires positive integer length and dimensions", 3)
  end
  local positions = {}
  for position = 0, length - 1 do
    local row = {}
    for dimension = 1, dimensions do
      local index = math.floor((dimension - 1) / 2)
      local angle = position / (10000 ^ (2 * index / dimensions))
      row[dimension] = dimension % 2 == 1 and math.sin(angle) or math.cos(angle)
    end
    positions[position + 1] = row
  end
  return tf.constant(graph, { positions }, name .. "/encoding", dtype)
end

Layers.SinusoidalPositionalEncoding = Layers.sinusoidal_positional_encoding

function Layers.learned_positional_embedding(graph, length, dimensions, options)
  options = options or {}
  local name = options.name or "learned_positional_embedding"
  local dtype = options.dtype or "float32"
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 or
      type(dimensions) ~= "number" or dimensions % 1 ~= 0 or dimensions < 1 then
    error(name .. " requires positive integer length and dimensions", 3)
  end
  local weights = tf.variable(graph, random_array({ length, dimensions },
    0.02), name .. "/embeddings", { dtype = dtype })
  local output = tf.expand_dims(graph, weights.read, 0, name .. "/output",
    dtype)
  return { output = output, embeddings = weights, variables = { weights },
    initializers = { weights.initializer } }
end

Layers.LearnedPositionalEmbedding = Layers.learned_positional_embedding

function Layers.positional_encoding(graph, length, dimensions, options)
  options = options or {}
  if options.trainable then
    return Layers.learned_positional_embedding(graph, length, dimensions,
      options)
  end
  return {
    output = Layers.sinusoidal_positional_encoding(graph, length, dimensions,
      options),
    variables = {},
    initializers = {},
  }
end

Layers.PositionalEncoding = Layers.positional_encoding

function Layers.padding_mask(graph, lengths, options)
  options = options or {}
  local name = options.name or "padding_mask"
  if type(lengths) ~= "table" or #lengths == 0 then
    error(name .. " requires a non-empty lengths table", 3)
  end
  local size = options.maxlen
  if size == nil then
    size = 0
    for _, length in ipairs(lengths) do
      if type(length) ~= "number" or length % 1 ~= 0 or length < 0 then
        error(name .. " lengths must be non-negative integers", 3)
      end
      if length > size then size = length end
    end
  end
  local batch = {}
  for index, length in ipairs(lengths) do
    local row = {}
    for position = 1, size do row[position] = position <= length end
    batch[index] = { row }
  end
  return tf.constant(graph, batch, name .. "/mask", "bool")
end

Layers.PaddingMask = Layers.padding_mask

function Layers.relative_position_bias(graph, length, heads, options)
  options = options or {}
  local name = options.name or "relative_position_bias"
  local dtype = options.dtype or "float32"
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 or
      type(heads) ~= "number" or heads % 1 ~= 0 or heads < 1 then
    error(name .. " requires positive integer length and heads", 3)
  end
  local bias = tf.variable(graph, random_array({ heads, length, length }, 0.02),
    name .. "/bias", { dtype = dtype })
  return { bias = bias.read, variable = bias, variables = { bias },
    initializers = { bias.initializer } }
end

Layers.RelativePositionBias = Layers.relative_position_bias

local function extend_list(target, values)
  for _, value in ipairs(values or {}) do target[#target + 1] = value end
  return target
end

function Layers.feed_forward(graph, input, units, options)
  options = options or {}
  local name = options.name or "feed_forward"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error(name .. " units must be a positive integer", 3)
  end
  local batch, steps, dimension = shape[1], shape[2], shape[3]
  local flat = tf.reshape(graph, input, { batch * steps, dimension },
    name .. "/flat", dtype)
  local first = Layers.dense(graph, flat, units,
    { input_shape = { batch * steps, dimension }, name = name .. "/first",
      dtype = dtype })
  local activated = activation_output(graph, first.output, options.activation,
    name .. "/activation", dtype)
  local second = Layers.dense(graph, activated, dimension,
    { input_shape = { batch * steps, units }, name = name .. "/second",
      dtype = dtype })
  local output = tf.reshape(graph, second.output, { batch, steps, dimension },
    name .. "/output", dtype)
  local variables = extend_list(extend_list({}, first.variables), second.variables)
  local initializers = extend_list(extend_list({}, first.initializers),
    second.initializers)
  return { output = output, variables = variables,
    initializers = initializers }
end

Layers.FeedForward = Layers.feed_forward

function Layers.position_wise_feed_forward(graph, input, units, options)
  return Layers.feed_forward(graph, input, units, options)
end

Layers.PositionWiseFeedForward = Layers.position_wise_feed_forward

function Layers.transformer_encoder_block(graph, input, options)
  options = options or {}
  local name = options.name or "transformer_encoder_block"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local heads = options.num_heads or 1
  local key_dim = options.key_dim or math.floor(shape[3] / heads)
  local attention = Layers.multi_head_attention(graph, input, input, input, {
    input_shape = shape, num_heads = heads, key_dim = key_dim,
    value_dim = options.value_dim, use_bias = options.use_bias,
    name = name .. "/attention", dtype = dtype,
  })
  local attention_residual = tf.add(graph, input, attention.output,
    name .. "/attention_residual", dtype)
  local first_norm = Layers.layer_normalization(graph, attention_residual,
    { input_shape = shape, name = name .. "/norm1", dtype = dtype,
      epsilon = options.epsilon })
  local ff_dim = options.ff_dim or shape[3] * 4
  local feed = Layers.feed_forward(graph, first_norm.output, ff_dim,
    { input_shape = shape, activation = options.activation,
      name = name .. "/feed_forward", dtype = dtype })
  local feed_residual = tf.add(graph, first_norm.output, feed.output,
    name .. "/feed_residual", dtype)
  local second_norm = Layers.layer_normalization(graph, feed_residual,
    { input_shape = shape, name = name .. "/norm2", dtype = dtype,
      epsilon = options.epsilon })
  local variables = {}
  extend_list(variables, attention.variables)
  extend_list(variables, first_norm.variables)
  extend_list(variables, feed.variables)
  extend_list(variables, second_norm.variables)
  local initializers = {}
  extend_list(initializers, attention.initializers)
  extend_list(initializers, first_norm.initializers)
  extend_list(initializers, feed.initializers)
  extend_list(initializers, second_norm.initializers)
  return { output = second_norm.output, variables = variables,
    initializers = initializers, attention = attention }
end

Layers.TransformerEncoderBlock = Layers.transformer_encoder_block

function Layers.transformer_encoder(graph, input, options)
  options = options or {}
  local name = options.name or "transformer_encoder"
  local layers = options.layers or 1
  if type(layers) ~= "number" or layers % 1 ~= 0 or layers < 1 then
    error(name .. " layers must be a positive integer", 3)
  end
  local output, variables, initializers = input, {}, {}
  for index = 1, layers do
    local block = Layers.transformer_encoder_block(graph, output, {
      input_shape = options.input_shape, num_heads = options.num_heads,
      key_dim = options.key_dim, value_dim = options.value_dim,
      use_bias = options.use_bias, ff_dim = options.ff_dim,
      activation = options.activation, epsilon = options.epsilon,
      name = name .. "/block_" .. index, dtype = options.dtype,
    })
    output = block.output
    extend_list(variables, block.variables)
    extend_list(initializers, block.initializers)
  end
  return { output = output, variables = variables,
    initializers = initializers }
end

Layers.TransformerEncoder = Layers.transformer_encoder

function Layers.token_position_embedding(graph, input, vocabulary, dimensions,
    options)
  options = options or {}
  local name = options.name or "token_position_embedding"
  local dtype = options.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 token input", 3)
  end
  local embedding = Layers.embedding(graph, input, vocabulary, dimensions, {
    name = name .. "/embedding", dtype = dtype,
  })
  local positions
  if options.trainable then
    positions = Layers.learned_positional_embedding(graph, shape[2],
      dimensions, { name = name .. "/positional", dtype = dtype })
  else
    positions = { output = Layers.sinusoidal_positional_encoding(graph,
      shape[2], dimensions, { name = name .. "/positional", dtype = dtype }),
      variables = {}, initializers = {} }
  end
  local output = tf.add(graph, embedding.output, positions.output,
    name .. "/output", dtype)
  local variables = extend_list(extend_list({}, embedding.variables),
    positions.variables)
  local initializers = extend_list(extend_list({}, embedding.initializers),
    positions.initializers)
  return { output = output, variables = variables,
    initializers = initializers }
end

Layers.TokenPositionEmbedding = Layers.token_position_embedding

function Layers.masked_multi_head_attention(graph, input, options)
  options = options or {}
  local name = options.name or "masked_multi_head_attention"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 3 then
    error(name .. " requires a rank-3 input shape", 3)
  end
  local mask = options.attention_mask or options.mask or
    Layers.causal_mask(graph, shape[2], { name = name .. "/causal_mask" })
  local attention_options = {}
  for key, value in pairs(options) do attention_options[key] = value end
  attention_options.input_shape = shape
  attention_options.attention_mask = mask
  attention_options.name = name .. "/attention"
  return Layers.multi_head_attention(graph, input, input, input,
    attention_options)
end

Layers.MaskedMultiHeadAttention = Layers.masked_multi_head_attention

function Layers.cross_attention(graph, query, key_value, options)
  options = options or {}
  local name = options.name or "cross_attention"
  local query_shape = options.query_shape or options.input_shape or query.shape
  local key_shape = options.key_shape or key_value.shape
  if type(query_shape) ~= "table" or #query_shape ~= 3 or
      type(key_shape) ~= "table" or #key_shape ~= 3 then
    error(name .. " requires rank-3 query and key/value shapes", 3)
  end
  local attention_options = {}
  for key, value in pairs(options) do attention_options[key] = value end
  attention_options.query_shape = query_shape
  attention_options.key_shape = key_shape
  attention_options.value_shape = key_shape
  attention_options.name = name .. "/attention"
  return Layers.multi_head_attention(graph, query, key_value, key_value,
    attention_options)
end

Layers.CrossAttention = Layers.cross_attention

function Layers.transformer_decoder_block(graph, input, encoder_output, options)
  options = options or {}
  local name = options.name or "transformer_decoder_block"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  local encoder_shape = options.encoder_shape or encoder_output.shape
  if type(shape) ~= "table" or #shape ~= 3 or type(encoder_shape) ~= "table" or
      #encoder_shape ~= 3 then
    error(name .. " requires rank-3 input and encoder shapes", 3)
  end
  local heads = options.num_heads or 1
  local key_dim = options.key_dim or math.floor(shape[3] / heads)
  local self_attention = Layers.masked_multi_head_attention(graph, input, {
    input_shape = shape, num_heads = heads, key_dim = key_dim,
    value_dim = options.value_dim, use_bias = options.use_bias,
    name = name .. "/self_attention", dtype = dtype,
  })
  local self_residual = tf.add(graph, input, self_attention.output,
    name .. "/self_residual", dtype)
  local first_norm = Layers.layer_normalization(graph, self_residual,
    { input_shape = shape, name = name .. "/norm1", dtype = dtype,
      epsilon = options.epsilon })
  local cross = Layers.cross_attention(graph, first_norm.output,
    encoder_output, { query_shape = shape, key_shape = encoder_shape,
      num_heads = heads, key_dim = key_dim, value_dim = options.value_dim,
      use_bias = options.use_bias, name = name .. "/cross_attention",
      dtype = dtype })
  local cross_residual = tf.add(graph, first_norm.output, cross.output,
    name .. "/cross_residual", dtype)
  local second_norm = Layers.layer_normalization(graph, cross_residual,
    { input_shape = shape, name = name .. "/norm2", dtype = dtype,
      epsilon = options.epsilon })
  local ff_dim = options.ff_dim or shape[3] * 4
  local feed = Layers.feed_forward(graph, second_norm.output, ff_dim,
    { input_shape = shape, activation = options.activation,
      name = name .. "/feed_forward", dtype = dtype })
  local feed_residual = tf.add(graph, second_norm.output, feed.output,
    name .. "/feed_residual", dtype)
  local third_norm = Layers.layer_normalization(graph, feed_residual,
    { input_shape = shape, name = name .. "/norm3", dtype = dtype,
      epsilon = options.epsilon })
  local variables, initializers = {}, {}
  for _, layer in ipairs({ self_attention, first_norm, cross, second_norm,
      feed, third_norm }) do
    extend_list(variables, layer.variables)
    extend_list(initializers, layer.initializers)
  end
  return { output = third_norm.output, variables = variables,
    initializers = initializers, self_attention = self_attention,
    cross_attention = cross }
end

Layers.TransformerDecoderBlock = Layers.transformer_decoder_block

function Layers.transformer_decoder(graph, input, encoder_output, options)
  options = options or {}
  local name = options.name or "transformer_decoder"
  local layers = options.layers or 1
  if type(layers) ~= "number" or layers % 1 ~= 0 or layers < 1 then
    error(name .. " layers must be a positive integer", 3)
  end
  local output, variables, initializers = input, {}, {}
  for index = 1, layers do
    local block = Layers.transformer_decoder_block(graph, output,
      encoder_output, { input_shape = options.input_shape,
        encoder_shape = options.encoder_shape, num_heads = options.num_heads,
        key_dim = options.key_dim, value_dim = options.value_dim,
        use_bias = options.use_bias, ff_dim = options.ff_dim,
        activation = options.activation, epsilon = options.epsilon,
        name = name .. "/block_" .. index, dtype = options.dtype })
    output = block.output
    extend_list(variables, block.variables)
    extend_list(initializers, block.initializers)
  end
  return { output = output, variables = variables,
    initializers = initializers }
end

Layers.TransformerDecoder = Layers.transformer_decoder

function Layers.transformer(graph, encoder_input, decoder_input, options)
  options = options or {}
  local name = options.name or "transformer"
  local encoded = Layers.transformer_encoder(graph, encoder_input, {
    input_shape = options.encoder_input_shape, num_heads = options.num_heads,
    key_dim = options.key_dim, value_dim = options.value_dim,
    use_bias = options.use_bias, ff_dim = options.ff_dim,
    activation = options.activation, epsilon = options.epsilon,
    layers = options.encoder_layers, name = name .. "/encoder",
    dtype = options.dtype,
  })
  local decoded = Layers.transformer_decoder(graph, decoder_input,
    encoded.output, { input_shape = options.decoder_input_shape,
      encoder_shape = options.encoder_input_shape,
      num_heads = options.num_heads, key_dim = options.key_dim,
      value_dim = options.value_dim, use_bias = options.use_bias,
      ff_dim = options.ff_dim, activation = options.activation,
      epsilon = options.epsilon, layers = options.decoder_layers,
      name = name .. "/decoder", dtype = options.dtype })
  local variables, initializers = {}, {}
  extend_list(variables, encoded.variables)
  extend_list(variables, decoded.variables)
  extend_list(initializers, encoded.initializers)
  extend_list(initializers, decoded.initializers)
  return { output = decoded.output, variables = variables,
    initializers = initializers }
end

Layers.Transformer = Layers.transformer

local function zeros_state(graph, batch, units, name, dtype)
  return tf.constant(graph, filled({ batch, units }, 0), name, dtype)
end

function Layers.rnn_cell(graph, input, state, units, options)
  options = options or {}
  local name = options.name or "rnn_cell"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error(name .. " units must be a positive integer", 3)
  end
  if state == nil then
    state = zeros_state(graph, shape[1], units, name .. "/initial_state",
      dtype)
  end
  local bound = 1 / math.sqrt(shape[2])
  local kernel = tf.variable(graph, random_array({ shape[2], units }, bound),
    name .. "/kernel", { dtype = dtype })
  local recurrent = tf.variable(graph, random_array({ units, units }, bound),
    name .. "/recurrent_kernel", { dtype = dtype })
  local bias = tf.variable(graph, filled({ units }, 0), name .. "/bias",
    { dtype = dtype })
  local projected = tf.add(graph, tf.matmul(graph, input, kernel.read,
    name .. "/projected", dtype), tf.matmul(graph, state, recurrent.read,
    name .. "/recurrent_projected", dtype), name .. "/combined", dtype)
  projected = tf.add(graph, projected, bias.read, name .. "/biased", dtype)
  local output = tf.nn.tanh(graph, projected, name .. "/output", dtype)
  return { output = output, state = output,
    variables = { kernel, recurrent, bias },
    initializers = { kernel.initializer, recurrent.initializer,
      bias.initializer } }
end

Layers.RNNCell = Layers.rnn_cell

local function gate_slice(graph, gates, index, units, name, dtype)
  return tf.reshape(graph, tf.slice(graph, gates,
    { 0, index * units }, { -1, units }, name .. "/slice", dtype),
    { -1, units }, name, dtype)
end

function Layers.lstm_cell(graph, input, state_h, state_c, units, options)
  options = options or {}
  local name = options.name or "lstm_cell"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error(name .. " units must be a positive integer", 3)
  end
  if state_h == nil then
    state_h = zeros_state(graph, shape[1], units, name .. "/initial_h", dtype)
  end
  if state_c == nil then
    state_c = zeros_state(graph, shape[1], units, name .. "/initial_c", dtype)
  end
  local bound = 1 / math.sqrt(shape[2])
  local kernel = tf.variable(graph, random_array({ shape[2], units * 4 },
    bound), name .. "/kernel", { dtype = dtype })
  local recurrent = tf.variable(graph, random_array({ units, units * 4 },
    bound), name .. "/recurrent_kernel", { dtype = dtype })
  local bias = tf.variable(graph, filled({ units * 4 }, 0), name .. "/bias",
    { dtype = dtype })
  local gates = tf.add(graph, tf.matmul(graph, input, kernel.read,
    name .. "/projected", dtype), tf.matmul(graph, state_h, recurrent.read,
    name .. "/recurrent_projected", dtype), name .. "/combined", dtype)
  gates = tf.add(graph, gates, bias.read, name .. "/biased", dtype)
  local input_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 0, units,
    name .. "/input_gate_raw", dtype), name .. "/input_gate", dtype)
  local forget_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 1, units,
    name .. "/forget_gate_raw", dtype), name .. "/forget_gate", dtype)
  local candidate = tf.nn.tanh(graph, gate_slice(graph, gates, 2, units,
    name .. "/candidate_raw", dtype), name .. "/candidate", dtype)
  local output_gate = tf.nn.sigmoid(graph, gate_slice(graph, gates, 3, units,
    name .. "/output_gate_raw", dtype), name .. "/output_gate", dtype)
  local cell = tf.add(graph, tf.mul(graph, forget_gate, state_c,
    name .. "/forgotten", dtype), tf.mul(graph, input_gate, candidate,
    name .. "/candidate_contribution", dtype), name .. "/cell", dtype)
  local output = tf.mul(graph, output_gate, tf.nn.tanh(graph, cell,
    name .. "/cell_activated", dtype), name .. "/output", dtype)
  return { output = output, state_h = output, state_c = cell,
    variables = { kernel, recurrent, bias },
    initializers = { kernel.initializer, recurrent.initializer,
      bias.initializer } }
end

Layers.LSTMCell = Layers.lstm_cell

function Layers.gru_cell(graph, input, state, units, options)
  options = options or {}
  local name = options.name or "gru_cell"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 2 then
    error(name .. " requires a rank-2 input", 3)
  end
  if type(units) ~= "number" or units % 1 ~= 0 or units < 1 then
    error(name .. " units must be a positive integer", 3)
  end
  if state == nil then
    state = zeros_state(graph, shape[1], units, name .. "/initial_state",
      dtype)
  end
  local bound = 1 / math.sqrt(shape[2])
  local kernel = tf.variable(graph, random_array({ shape[2], units * 3 },
    bound), name .. "/kernel", { dtype = dtype })
  local recurrent = tf.variable(graph, random_array({ units, units * 3 },
    bound), name .. "/recurrent_kernel", { dtype = dtype })
  local bias = tf.variable(graph, filled({ units * 3 }, 0), name .. "/bias",
    { dtype = dtype })
  local projected = tf.matmul(graph, input, kernel.read,
    name .. "/projected", dtype)
  local recurrent_projected = tf.matmul(graph, state, recurrent.read,
    name .. "/recurrent_projected", dtype)
  projected = tf.add(graph, projected, bias.read, name .. "/biased", dtype)
  local update = tf.nn.sigmoid(graph, tf.add(graph, gate_slice(graph,
    projected, 0, units, name .. "/update_projected", dtype),
    gate_slice(graph, recurrent_projected, 0, units,
      name .. "/update_recurrent", dtype), name .. "/update_sum", dtype),
    name .. "/update_gate", dtype)
  local reset = tf.nn.sigmoid(graph, tf.add(graph, gate_slice(graph,
    projected, 1, units, name .. "/reset_projected", dtype),
    gate_slice(graph, recurrent_projected, 1, units,
      name .. "/reset_recurrent", dtype), name .. "/reset_sum", dtype),
    name .. "/reset_gate", dtype)
  local candidate = tf.nn.tanh(graph, tf.add(graph, gate_slice(graph,
    projected, 2, units, name .. "/candidate_projected", dtype),
    tf.mul(graph, reset, gate_slice(graph, recurrent_projected, 2, units,
      name .. "/candidate_recurrent", dtype), name .. "/reset_candidate",
    dtype), name .. "/candidate_sum", dtype), name .. "/candidate", dtype)
  local one_minus_update = tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), update, name .. "/one_minus_update", dtype)
  local output = tf.add(graph, tf.mul(graph, one_minus_update, candidate,
    name .. "/candidate_contribution", dtype), tf.mul(graph, update, state,
    name .. "/state_contribution", dtype), name .. "/output", dtype)
  return { output = output, state = output,
    variables = { kernel, recurrent, bias },
    initializers = { kernel.initializer, recurrent.initializer,
      bias.initializer } }
end

Layers.GRUCell = Layers.gru_cell

function Layers.simple_rnn(graph, input, units, options)
  options = options or {}
  local name = options.name or "simple_rnn"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local state, outputs, variables, initializers = nil, {}, {}, {}
  for step = 1, shape[2] do
    local current = tf.reshape(graph, tf.slice(graph, input,
      { 0, step - 1, 0 }, { shape[1], 1, shape[3] }, name .. "/slice_" .. step,
      dtype), { shape[1], shape[3] }, name .. "/step_" .. step, dtype)
    local cell = Layers.rnn_cell(graph, current, state, units,
      { input_shape = { shape[1], shape[3] }, name = name .. "/cell_" .. step,
        dtype = dtype })
    state = cell.state
    outputs[step] = cell.output
    extend_list(variables, cell.variables)
    extend_list(initializers, cell.initializers)
  end
  local output = tf.stack(graph, outputs, 1, name .. "/output", dtype)
  return { output = output, state = state, variables = variables,
    initializers = initializers }
end

Layers.SimpleRNN = Layers.simple_rnn

function Layers.lstm(graph, input, units, options)
  options = options or {}
  local name = options.name or "lstm"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local state_h, state_c, outputs, variables, initializers = nil, nil, {}, {}, {}
  for step = 1, shape[2] do
    local current = tf.reshape(graph, tf.slice(graph, input,
      { 0, step - 1, 0 }, { shape[1], 1, shape[3] }, name .. "/slice_" .. step,
      dtype), { shape[1], shape[3] }, name .. "/step_" .. step, dtype)
    local cell = Layers.lstm_cell(graph, current, state_h, state_c, units,
      { input_shape = { shape[1], shape[3] }, name = name .. "/cell_" .. step,
        dtype = dtype })
    state_h, state_c = cell.state_h, cell.state_c
    outputs[step] = cell.output
    extend_list(variables, cell.variables)
    extend_list(initializers, cell.initializers)
  end
  local output = tf.stack(graph, outputs, 1, name .. "/output", dtype)
  return { output = output, state_h = state_h, state_c = state_c,
    variables = variables, initializers = initializers }
end

Layers.LSTM = Layers.lstm

function Layers.gru(graph, input, units, options)
  options = options or {}
  local name = options.name or "gru"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local state, outputs, variables, initializers = nil, {}, {}, {}
  for step = 1, shape[2] do
    local current = tf.reshape(graph, tf.slice(graph, input,
      { 0, step - 1, 0 }, { shape[1], 1, shape[3] }, name .. "/slice_" .. step,
      dtype), { shape[1], shape[3] }, name .. "/step_" .. step, dtype)
    local cell = Layers.gru_cell(graph, current, state, units,
      { input_shape = { shape[1], shape[3] }, name = name .. "/cell_" .. step,
        dtype = dtype })
    state = cell.state
    outputs[step] = cell.output
    extend_list(variables, cell.variables)
    extend_list(initializers, cell.initializers)
  end
  local output = tf.stack(graph, outputs, 1, name .. "/output", dtype)
  return { output = output, state = state, variables = variables,
    initializers = initializers }
end

Layers.GRU = Layers.gru

function Layers.rnn(graph, input, units, options)
  options = options or {}
  local kind = options.cell or options.cell_type or "simple"
  if kind == "simple" or kind == "rnn" then
    return Layers.simple_rnn(graph, input, units, options)
  elseif kind == "lstm" then
    return Layers.lstm(graph, input, units, options)
  elseif kind == "gru" then
    return Layers.gru(graph, input, units, options)
  end
  error((options.name or "rnn") .. " unsupported cell type " ..
    tostring(kind), 3)
end

Layers.RNN = Layers.rnn

function Layers.bidirectional_simple_rnn(graph, input, units, options)
  options = options or {}
  local name = options.name or "bidirectional_simple_rnn"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local forward = Layers.simple_rnn(graph, input, units,
    { input_shape = shape, name = name .. "/forward", dtype = dtype })
  local reversed = tf.reverse(graph, input, { 1 }, name .. "/reversed", dtype)
  local backward = Layers.simple_rnn(graph, reversed, units,
    { input_shape = shape, name = name .. "/backward", dtype = dtype })
  local backward_output = tf.reverse(graph, backward.output, { 1 },
    name .. "/backward_output", dtype)
  local output = tf.concat(graph, { forward.output, backward_output }, 2,
    name .. "/output", dtype)
  local variables, initializers = {}, {}
  extend_list(variables, forward.variables)
  extend_list(variables, backward.variables)
  extend_list(initializers, forward.initializers)
  extend_list(initializers, backward.initializers)
  return { output = output, forward_state = forward.state,
    backward_state = backward.state, variables = variables,
    initializers = initializers }
end

Layers.BidirectionalSimpleRNN = Layers.bidirectional_simple_rnn

function Layers.bidirectional_lstm(graph, input, units, options)
  options = options or {}
  local name = options.name or "bidirectional_lstm"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local forward = Layers.lstm(graph, input, units,
    { input_shape = shape, name = name .. "/forward", dtype = dtype })
  local reversed = tf.reverse(graph, input, { 1 }, name .. "/reversed", dtype)
  local backward = Layers.lstm(graph, reversed, units,
    { input_shape = shape, name = name .. "/backward", dtype = dtype })
  local backward_output = tf.reverse(graph, backward.output, { 1 },
    name .. "/backward_output", dtype)
  local output = tf.concat(graph, { forward.output, backward_output }, 2,
    name .. "/output", dtype)
  local variables, initializers = {}, {}
  extend_list(variables, forward.variables)
  extend_list(variables, backward.variables)
  extend_list(initializers, forward.initializers)
  extend_list(initializers, backward.initializers)
  return { output = output, forward_state_h = forward.state_h,
    forward_state_c = forward.state_c, backward_state_h = backward.state_h,
    backward_state_c = backward.state_c, variables = variables,
    initializers = initializers }
end

Layers.BidirectionalLSTM = Layers.bidirectional_lstm

function Layers.deep_rnn(graph, input, units, options)
  options = options or {}
  local name = options.name or "deep_rnn"
  local layers = options.layers or 1
  if type(layers) ~= "number" or layers % 1 ~= 0 or layers < 1 then
    error(name .. " layers must be a positive integer", 3)
  end
  local output, variables, initializers = input, {}, {}
  local state
  for index = 1, layers do
    local recurrent = Layers.rnn(graph, output, units, {
      input_shape = options.input_shape, cell = options.cell,
      name = name .. "/layer_" .. index, dtype = options.dtype,
    })
    output = recurrent.output
    state = recurrent.state
    extend_list(variables, recurrent.variables)
    extend_list(initializers, recurrent.initializers)
  end
  return { output = output, state = state, variables = variables,
    initializers = initializers }
end

Layers.DeepRNN = Layers.deep_rnn

function Layers.sequence_mask(graph, lengths, length, options)
  options = options or {}
  local name = options.name or "sequence_mask"
  if type(length) ~= "number" or length % 1 ~= 0 or length < 1 then
    error(name .. " length must be a positive integer", 3)
  end
  local range = {}
  for position = 0, length - 1 do range[position + 1] = position end
  local range_value = tf.constant(graph, range, name .. "/range", "int32")
  local expanded = tf.expand_dims(graph, tf.cast(graph, lengths,
    lengths.dtype or "int32", "int32", name .. "/lengths"), 1,
    name .. "/expanded", "int32")
  return tf.less(graph, range_value, expanded, name .. "/mask", "int32")
end

Layers.SequenceMask = Layers.sequence_mask

function Layers.masking(graph, input, options)
  options = options or {}
  local name = options.name or "masking"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local mask_value = tf.constant(graph, options.mask_value or 0,
    name .. "/mask_value", dtype)
  local difference = tf.abs(graph, tf.sub(graph, input, mask_value,
    name .. "/difference", dtype), name .. "/absolute", dtype)
  local totals = tf.reduce_sum(graph, difference, { shape[3] and 2 or 2 },
    name .. "/totals", dtype, false)
  local mask = tf.greater(graph, totals, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/mask", dtype)
  return { output = input, mask = mask }
end

Layers.Masking = Layers.masking

local function broadcast_mask(graph, mask, name, axis)
  local cast = tf.cast(graph, mask, mask.dtype or "bool", "bool",
    name .. "/cast")
  return tf.expand_dims(graph, cast, axis, name .. "/expanded", "bool")
end

function Layers.masked_softmax(graph, input, mask, options)
  options = options or {}
  local name = options.name or "masked_softmax"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local expanded = broadcast_mask(graph, mask, name, 2)
  local fill = tf.constant(graph, -1e9, name .. "/fill", dtype)
  local masked = tf.where(graph, expanded, input, fill, name .. "/masked",
    dtype)
  local maximum = tf.reduce_max(graph, masked, { 1 },
    name .. "/maximum", dtype, true)
  local exponential = tf.exp(graph, tf.sub(graph, masked, maximum,
    name .. "/shifted", dtype), name .. "/exponential", dtype)
  local denominator = tf.reduce_sum(graph, exponential, { 1 },
    name .. "/denominator", dtype, true)
  local probabilities = tf.div(graph, exponential, denominator,
    name .. "/probabilities", dtype)
  local weights = tf.cast(graph, expanded, "bool", dtype, name .. "/weights")
  return tf.mul(graph, probabilities, weights, name .. "/output", dtype)
end

Layers.MaskedSoftmax = Layers.masked_softmax

function Layers.masked_mean(graph, input, mask, options)
  options = options or {}
  local name = options.name or "masked_mean"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local expanded = tf.cast(graph, broadcast_mask(graph, mask, name, 2),
    "bool", dtype, name .. "/weights")
  local weighted = tf.mul(graph, input, expanded, name .. "/weighted", dtype)
  local total = tf.reduce_sum(graph, weighted, { 1 }, name .. "/total", dtype,
    false)
  local count = tf.reduce_sum(graph, expanded, { 1 }, name .. "/count", dtype,
    false)
  count = tf.maximum(graph, count, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_count", dtype)
  return tf.div(graph, total, count, name .. "/output", dtype)
end

Layers.MaskedMean = Layers.masked_mean

function Layers.masked_max(graph, input, mask, options)
  options = options or {}
  local name = options.name or "masked_max"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = static_shape(input, options, name)
  if #shape ~= 3 then
    error(name .. " requires a rank-3 input", 3)
  end
  local expanded = broadcast_mask(graph, mask, name, 2)
  local fill = tf.constant(graph, -1e9, name .. "/fill", dtype)
  local masked = tf.where(graph, expanded, input, fill, name .. "/masked",
    dtype)
  return tf.reduce_max(graph, masked, { 1 }, name .. "/output", dtype, false)
end

Layers.MaskedMax = Layers.masked_max

return Layers
