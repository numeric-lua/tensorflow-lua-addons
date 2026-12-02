local tf = require("tensorflow")
local Ops = require("tensorflow_addons.ops")

local Regularizers = {}

local function finite_nonnegative(value, label)
  if type(value) ~= "number" or value ~= value or value < 0 or
      value == math.huge then
    error(label .. " must be finite and non-negative", 3)
  end
  return value
end

local function scalar_loss(graph, values, factor, name, dtype)
  local total = Ops.sum_all(graph, values, name .. "/sum", dtype)
  return tf.mul(graph, total, tf.constant(graph, factor, name .. "/factor",
    dtype), name .. "/loss", dtype)
end

function Regularizers.l1(graph, input, options)
  options = options or {}
  local name = options.name or "l1"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local absolute = tf.abs(graph, input, name .. "/absolute", dtype)
  return scalar_loss(graph, absolute, factor, name, dtype)
end

function Regularizers.l2(graph, input, options)
  options = options or {}
  local name = options.name or "l2"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  return scalar_loss(graph, squared, factor, name, dtype)
end

function Regularizers.l1_l2(graph, input, options)
  options = options or {}
  local name = options.name or "l1_l2"
  local dtype = options.dtype or input.dtype or "float32"
  local l1 = finite_nonnegative(options.l1 or 0.01, name .. " l1")
  local l2 = finite_nonnegative(options.l2 or 0.01, name .. " l2")
  local absolute = tf.abs(graph, input, name .. "/absolute", dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local l1_loss = scalar_loss(graph, absolute, l1, name .. "/l1", dtype)
  local l2_loss = scalar_loss(graph, squared, l2, name .. "/l2", dtype)
  return tf.add(graph, l1_loss, l2_loss, name .. "/loss", dtype)
end

local function identity_matrix(graph, count, name, dtype)
  local values = {}
  for row = 1, count do
    values[row] = {}
    for column = 1, count do
      values[row][column] = row == column and 1 or 0
    end
  end
  return tf.constant(graph, values, name, dtype)
end

function Regularizers.orthogonal(graph, input, options)
  options = options or {}
  local name = options.name or "orthogonal"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a rank-2 weight matrix", 3)
  end
  local transposed = tf.transpose(graph, input, { 1, 0 }, name .. "/transpose",
    dtype)
  local gram = tf.matmul(graph, transposed, input, name .. "/gram", dtype)
  local identity = identity_matrix(graph, shape[2], name .. "/identity", dtype)
  local difference = tf.sub(graph, gram, identity, name .. "/difference", dtype)
  local squared = tf.square(graph, difference, name .. "/squared", dtype)
  return scalar_loss(graph, squared, factor, name, dtype)
end

function Regularizers.total_variation(graph, input, options)
  options = options or {}
  local name = options.name or "total_variation"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape < 1 or #shape > 2 then
    error(name .. " supports rank-1 or rank-2 inputs", 3)
  end
  local total = nil
  local function add_difference(axis)
    local begin_left, begin_right, size_left, size_right = {}, {}, {}, {}
    for index = 1, #shape do
      begin_left[index] = 0
      begin_right[index] = 0
      size_left[index] = shape[index]
      size_right[index] = shape[index]
    end
    begin_left[axis] = 0
    begin_right[axis] = 1
    size_left[axis] = shape[axis] - 1
    size_right[axis] = shape[axis] - 1
    local left = tf.slice(graph, input, begin_left, size_left,
      name .. "/left_" .. axis, dtype)
    local right = tf.slice(graph, input, begin_right, size_right,
      name .. "/right_" .. axis, dtype)
    local difference = tf.abs(graph, tf.sub(graph, right, left,
      name .. "/difference_" .. axis, dtype), name .. "/absolute_" .. axis,
      dtype)
    local sum = Ops.sum_all(graph, difference, name .. "/sum_" .. axis, dtype)
    if total == nil then total = sum else
      total = tf.add(graph, total, sum, name .. "/combined_" .. axis, dtype)
    end
  end
  add_difference(#shape)
  if #shape >= 2 then add_difference(#shape - 1) end
  return tf.mul(graph, total, tf.constant(graph, factor, name .. "/factor",
    dtype), name .. "/loss", dtype)
end

function Regularizers.elastic_net(graph, input, options)
  options = options or {}
  local name = options.name or "elastic_net"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local ratio = options.l1_ratio or 0.5
  if type(ratio) ~= "number" or ratio < 0 or ratio > 1 then
    error(name .. " l1_ratio must be in [0, 1]", 3)
  end
  local l1 = Regularizers.l1(graph, input, { factor = factor * ratio,
    name = name .. "/l1", dtype = dtype })
  local l2 = Regularizers.l2(graph, input, { factor = factor * (1 - ratio),
    name = name .. "/l2", dtype = dtype })
  return tf.add(graph, l1, l2, name .. "/loss", dtype)
end

function Regularizers.group_lasso(graph, input, options)
  options = options or {}
  local name = options.name or "group_lasso"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local groups = options.groups or 2
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires a static input shape", 3)
  end
  local last = shape[#shape]
  if type(groups) ~= "number" or groups % 1 ~= 0 or groups < 1 or
      last % groups ~= 0 then
    error(name .. " groups must divide the last dimension", 3)
  end
  local group_size = last / groups
  local target = {}
  for index = 1, #shape - 1 do target[index] = shape[index] end
  target[#shape] = groups
  target[#shape + 1] = group_size
  local reshaped = tf.reshape(graph, input, target, name .. "/grouped", dtype)
  local squared = tf.square(graph, reshaped, name .. "/squared", dtype)
  local group_squares = tf.reduce_sum(graph, squared, { #target - 1 },
    name .. "/group_squares", dtype, false)
  local norms = tf.sqrt(graph, group_squares, name .. "/norms", dtype)
  return scalar_loss(graph, norms, factor, name, dtype)
end

local function last_axis_norm(graph, input, name, dtype)
  local squared = tf.square(graph, input, name .. "/squared", dtype)
  local total = tf.reduce_sum(graph, squared, { -1 }, name .. "/axis_sum",
    dtype, false)
  return tf.sqrt(graph, total, name .. "/norm", dtype)
end

function Regularizers.unit_norm_penalty(graph, input, options)
  options = options or {}
  local name = options.name or "unit_norm_penalty"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local norm = last_axis_norm(graph, input, name, dtype)
  local difference = tf.sub(graph, norm, tf.constant(graph, 1,
    name .. "/one", dtype), name .. "/difference", dtype)
  return scalar_loss(graph, tf.square(graph, difference,
    name .. "/difference_squared", dtype), factor, name, dtype)
end

function Regularizers.max_norm_penalty(graph, input, options)
  options = options or {}
  local name = options.name or "max_norm_penalty"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local maximum = options.max_value or 1
  finite_nonnegative(maximum, name .. " max_value")
  local norm = last_axis_norm(graph, input, name, dtype)
  local excess = tf.sub(graph, norm, tf.constant(graph, maximum,
    name .. "/maximum", dtype), name .. "/excess", dtype)
  excess = tf.maximum(graph, excess, tf.constant(graph, 0, name .. "/zero",
    dtype), name .. "/positive_excess", dtype)
  return scalar_loss(graph, tf.square(graph, excess,
    name .. "/excess_squared", dtype), factor, name, dtype)
end

function Regularizers.smoothness(graph, input, options)
  options = options or {}
  local name = options.name or "smoothness"
  local dtype = options.dtype or input.dtype or "float32"
  local factor = finite_nonnegative(options.factor or 0.01, name .. " factor")
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape < 1 then
    error(name .. " requires a static input shape", 3)
  end
  local axis = #shape
  local begin_left, begin_right, size_left, size_right = {}, {}, {}, {}
  for index = 1, #shape do
    begin_left[index] = 0
    begin_right[index] = 0
    size_left[index] = shape[index]
    size_right[index] = shape[index]
  end
  begin_right[axis] = 1
  size_left[axis] = shape[axis] - 1
  size_right[axis] = shape[axis] - 1
  local left = tf.slice(graph, input, begin_left, size_left,
    name .. "/left", dtype)
  local right = tf.slice(graph, input, begin_right, size_right,
    name .. "/right", dtype)
  local difference = tf.sub(graph, right, left, name .. "/difference", dtype)
  return scalar_loss(graph, tf.square(graph, difference, name .. "/squared",
    dtype), factor, name, dtype)
end

return Regularizers
