local Initializers = {}

local function validate_shape(shape, name)
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires a non-empty shape table", 3)
  end
  for _, value in ipairs(shape) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error(name .. " dimensions must be non-negative integers", 3)
    end
  end
end

local function fill(shape, value, depth)
  depth = depth or 1
  if depth > #shape then return value end
  local result = {}
  for index = 1, shape[depth] do
    result[index] = fill(shape, value, depth + 1)
  end
  return result
end

local function generator(seed)
  if seed == nil then return math.random end
  if type(seed) ~= "number" or seed % 1 ~= 0 then
    error("initializer seed must be an integer", 3)
  end
  local state = seed % 2147483647
  if state <= 0 then state = state + 2147483646 end
  return function()
    state = (state * 16807) % 2147483647
    return (state - 1) / 2147483646
  end
end

function Initializers.zeros(shape)
  validate_shape(shape, "zeros")
  return fill(shape, 0)
end

function Initializers.ones(shape)
  validate_shape(shape, "ones")
  return fill(shape, 1)
end

function Initializers.constant(shape, value)
  validate_shape(shape, "constant")
  if type(value) ~= "number" or value ~= value or value == math.huge or
      value == -math.huge then
    error("constant initializer value must be finite", 3)
  end
  return fill(shape, value)
end

local function standard_normal(random)
  local u1 = math.max(random(), 1e-12)
  local u2 = random()
  return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
end

function Initializers.random_normal(shape, options)
  options = options or {}
  validate_shape(shape, "random_normal")
  local mean = options.mean or 0
  local stddev = options.stddev or 0.05
  if type(mean) ~= "number" or type(stddev) ~= "number" or stddev < 0 or
      stddev == math.huge then
    error("random_normal requires finite mean and non-negative stddev", 3)
  end
  local random = generator(options.seed)
  local function build(depth)
    if depth > #shape then
      return mean + stddev * standard_normal(random)
    end
    local result = {}
    for index = 1, shape[depth] do result[index] = build(depth + 1) end
    return result
  end
  return build(1)
end

function Initializers.truncated_normal(shape, options)
  options = options or {}
  validate_shape(shape, "truncated_normal")
  local mean = options.mean or 0
  local stddev = options.stddev or 0.05
  local limit = options.limit or 2
  if type(mean) ~= "number" or type(stddev) ~= "number" or stddev < 0 or
      stddev == math.huge or type(limit) ~= "number" or limit <= 0 then
    error("truncated_normal requires valid mean, stddev, and limit", 3)
  end
  local random = generator(options.seed)
  local function sample()
    for _ = 1, 1000 do
      local value = standard_normal(random)
      if math.abs(value) <= limit then return mean + stddev * value end
    end
    return mean
  end
  local function build(depth)
    if depth > #shape then return sample() end
    local result = {}
    for index = 1, shape[depth] do result[index] = build(depth + 1) end
    return result
  end
  return build(1)
end

local function fans(shape, name)
  validate_shape(shape, name)
  if #shape < 2 then
    error(name .. " requires a rank >= 2 shape", 3)
  end
  local receptive = 1
  for index = 2, #shape - 1 do receptive = receptive * shape[index] end
  return shape[#shape - 1] * receptive, shape[#shape] * receptive
end

local function uniform_table(shape, limit, random, depth)
  depth = depth or 1
  if depth > #shape then return (random() * 2 - 1) * limit end
  local result = {}
  for index = 1, shape[depth] do
    result[index] = uniform_table(shape, limit, random, depth + 1)
  end
  return result
end

function Initializers.glorot_uniform(shape, options)
  options = options or {}
  local fan_in, fan_out = fans(shape, "glorot_uniform")
  local limit = math.sqrt(6 / (fan_in + fan_out))
  return uniform_table(shape, limit, generator(options.seed))
end

function Initializers.glorot_normal(shape, options)
  options = options or {}
  local fan_in, fan_out = fans(shape, "glorot_normal")
  return Initializers.random_normal(shape,
    { mean = 0, stddev = math.sqrt(2 / (fan_in + fan_out)),
      seed = options.seed })
end

function Initializers.he_uniform(shape, options)
  options = options or {}
  local fan_in = fans(shape, "he_uniform")
  local limit = math.sqrt(6 / fan_in)
  return uniform_table(shape, limit, generator(options.seed))
end

function Initializers.he_normal(shape, options)
  options = options or {}
  local fan_in = fans(shape, "he_normal")
  return Initializers.random_normal(shape,
    { mean = 0, stddev = math.sqrt(2 / fan_in), seed = options.seed })
end

function Initializers.lecun_uniform(shape, options)
  options = options or {}
  local fan_in = fans(shape, "lecun_uniform")
  local limit = math.sqrt(3 / fan_in)
  return uniform_table(shape, limit, generator(options.seed))
end

return Initializers
