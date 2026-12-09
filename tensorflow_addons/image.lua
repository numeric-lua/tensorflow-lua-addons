local tf = require("tensorflow")

local Image = {}

local function reverse(graph, input, axes, name)
  local desc = graph:new_operation("ReverseV2", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, axes, name .. "/axes", "int32"))
  desc:set_type("T", input.dtype or "float32")
  desc:set_type("Tidx", "int32")
  return desc:finish()
end

function Image.flip_left_right(graph, input, name)
  return reverse(graph, input, { 2 }, name or "flip_left_right")
end

function Image.flip_up_down(graph, input, name)
  return reverse(graph, input, { 1 }, name or "flip_up_down")
end

function Image.adjust_brightness(graph, input, delta, name)
  name = name or "adjust_brightness"
  local dtype = input.dtype or "float32"
  local value = tf.add(graph, input, tf.constant(graph, delta,
    name .. "/delta", dtype), name, dtype)
  return value
end

-- Adjust color saturation, following tf.image.adjust_saturation.  The op works
-- per RGB pixel; saturation 0 produces grayscale and 1 preserves the input.
function Image.adjust_saturation(graph, input, saturation, name)
  name = name or "adjust_saturation"
  local dtype = input.dtype or "float32"
  local scale
  if type(saturation) == "number" then
    if saturation ~= saturation or saturation < 0 or saturation == math.huge then
      error("adjust_saturation requires a finite non-negative saturation", 3)
    end
    scale = tf.constant(graph, saturation, name .. "/scale", "float32")
  else
    scale = tf.cast(graph, saturation, saturation.dtype or "float32",
      "float32", name .. "/scale")
  end
  local desc = graph:new_operation("AdjustSaturation", name)
  desc:add_input(input)
  desc:add_input(scale)
  desc:set_type("T", dtype)
  return desc:finish()
end

Image.AdjustSaturation = Image.adjust_saturation

-- Rotate hue, following tf.image.adjust_hue.  The delta is expressed in the
-- same normalized hue units as TensorFlow's helper (usually [-1, 1]).
function Image.adjust_hue(graph, input, delta, name)
  name = name or "adjust_hue"
  local dtype = input.dtype or "float32"
  local delta_op
  if type(delta) == "number" then
    if delta ~= delta or delta == math.huge or delta == -math.huge then
      error("adjust_hue requires a finite hue delta", 3)
    end
    delta_op = tf.constant(graph, delta, name .. "/delta", "float32")
  else
    delta_op = tf.cast(graph, delta, delta.dtype or "float32", "float32",
      name .. "/delta")
  end
  local desc = graph:new_operation("AdjustHue", name)
  desc:add_input(input)
  desc:add_input(delta_op)
  desc:set_type("T", dtype)
  return desc:finish()
end

Image.AdjustHue = Image.adjust_hue

local function pow_op(graph, input, exponent, name, dtype)
  local desc = graph:new_operation("Pow", name)
  desc:add_input(input)
  desc:add_input(exponent)
  desc:set_type("T", dtype)
  return desc:finish()
end

-- Gamma correction, following tf.image.adjust_gamma: gain * input^gamma.
function Image.adjust_gamma(graph, input, gamma, gain, name)
  name = name or "adjust_gamma"
  local dtype = input.dtype or "float32"
  if type(gamma) ~= "number" or gamma ~= gamma or gamma < 0 or
      gamma == math.huge then
    error("adjust_gamma requires a finite non-negative gamma", 3)
  end
  if gain == nil then gain = 1 end
  if type(gain) ~= "number" or gain ~= gain or gain < 0 or
      gain == math.huge then
    error("adjust_gamma requires a finite non-negative gain", 3)
  end
  local powered = pow_op(graph, input, tf.constant(graph, gamma,
    name .. "/gamma", dtype), name .. "/power", dtype)
  return tf.mul(graph, powered, tf.constant(graph, gain, name .. "/gain", dtype),
    name, dtype)
end

Image.AdjustGamma = Image.adjust_gamma

-- Contrast adjustment, following tf.image.adjust_contrast.  Each channel is
-- centered on its spatial mean and scaled by contrast.
function Image.adjust_contrast(graph, input, contrast, name)
  name = name or "adjust_contrast"
  local dtype = input.dtype or "float32"
  local contrast_op
  if type(contrast) == "number" then
    if contrast ~= contrast or contrast == math.huge or
        contrast == -math.huge then
      error("adjust_contrast requires a finite contrast factor", 3)
    end
    contrast_op = tf.constant(graph, contrast, name .. "/contrast_factor",
      "float32")
  else
    contrast_op = tf.cast(graph, contrast, contrast.dtype or "float32",
      "float32", name .. "/contrast_factor")
  end
  local desc = graph:new_operation("AdjustContrastv2", name)
  desc:add_input(input)
  desc:add_input(contrast_op)
  desc:set_type("T", dtype)
  return desc:finish()
end

Image.AdjustContrast = Image.adjust_contrast

local function color_convert(graph, op_type, input, name, dtype)
  local desc = graph:new_operation(op_type, name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

-- RGB/HSV and RGB/grayscale conversions.
function Image.rgb_to_hsv(graph, input, name)
  name = name or "rgb_to_hsv"
  return color_convert(graph, "RGBToHSV", input, name,
    input.dtype or "float32")
end

Image.RGBToHSV = Image.rgb_to_hsv

function Image.hsv_to_rgb(graph, input, name)
  name = name or "hsv_to_rgb"
  return color_convert(graph, "HSVToRGB", input, name,
    input.dtype or "float32")
end

Image.HSVToRGB = Image.hsv_to_rgb

function Image.rgb_to_grayscale(graph, input, name)
  name = name or "rgb_to_grayscale"
  local dtype = input.dtype or "float32"
  local channels = tf.split(graph, input, 3, -1, name .. "/channels", dtype)
  local red = tf.mul(graph, channels[1], tf.constant(graph, 0.2989,
    name .. "/red_weight", dtype), name .. "/red", dtype)
  local green = tf.mul(graph, channels[2], tf.constant(graph, 0.587,
    name .. "/green_weight", dtype), name .. "/green", dtype)
  local blue = tf.mul(graph, channels[3], tf.constant(graph, 0.114,
    name .. "/blue_weight", dtype), name .. "/blue", dtype)
  return tf.add(graph, tf.add(graph, red, green, name .. "/red_green", dtype),
    blue, name, dtype)
end

Image.RGBToGrayscale = Image.rgb_to_grayscale

function Image.grayscale_to_rgb(graph, input, name)
  name = name or "grayscale_to_rgb"
  local dtype = input.dtype or "float32"
  return tf.concat(graph, { input, input, input }, -1, name, dtype)
end

Image.GrayscaleToRGB = Image.grayscale_to_rgb

local function validate_resize_dimensions(height, width, name)
  for _, value in ipairs({ height, width }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " height and width must be positive integers", 3)
    end
  end
end

function Image.resize_nearest(graph, input, height, width, name)
  name = name or "resize_nearest"
  local dtype = input.dtype or "float32"
  local desc = graph:new_operation("ResizeNearestNeighbor", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { height, width }, name .. "/size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_string("align_corners", "false")
  return desc:finish()
end

-- Bilinear resize for rank-4 NHWC images.  Half-pixel centers match
-- tf.image.resize(..., method="bilinear") by default.
function Image.bilinear_resize(graph, input, height, width, name, options)
  options = options or {}
  name = name or "bilinear_resize"
  local dtype = options.dtype or input.dtype or "float32"
  validate_resize_dimensions(height, width, name)
  local desc = graph:new_operation("ResizeBilinear", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { height, width }, name .. "/size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  desc:set_bool("half_pixel_centers", options.half_pixel_centers ~= false)
  return desc:finish()
end

Image.BilinearResize = Image.bilinear_resize

-- Area resize for rank-4 NHWC float images.  Area interpolation averages the
-- source pixels covered by each destination pixel, matching
-- tf.image.resize(..., method="area").
function Image.area_resize(graph, input, height, width, name, options)
  options = options or {}
  name = name or "area_resize"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" then
    error(name .. " requires a float32 or float64 input", 3)
  end
  validate_resize_dimensions(height, width, name)
  local desc = graph:new_operation("ResizeArea", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { height, width }, name .. "/size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  return desc:finish()
end

Image.AreaResize = Image.area_resize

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

local function depthwise_conv(graph, input, filter, padding, name, dtype)
  local desc = graph:new_operation("DepthwiseConv2dNative", name)
  desc:add_input(input)
  desc:add_input(filter)
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, 1, 1 })
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  desc:set_string("padding", padding)
  desc:set_string("data_format", "NHWC")
  return desc:finish()
end

local function validate_filter_shape(value, name, allow_even)
  value = value or { 3, 3 }
  if type(value) ~= "table" or #value ~= 2 then
    error(name .. " filter_shape must be {height, width}", 4)
  end
  local height, width = value[1], value[2]
  for _, dimension in ipairs({ height, width }) do
    if type(dimension) ~= "number" or dimension % 1 ~= 0 or dimension < 1 then
      error(name .. " filter_shape dimensions must be positive integers", 4)
    end
    if not allow_even and dimension % 2 == 0 then
      error(name .. " filter_shape dimensions must be odd", 4)
    end
  end
  return height, width
end

local function gaussian_kernel_value(sigma, name)
  if type(sigma) ~= "number" or sigma ~= sigma or sigma <= 0 or
      sigma == math.huge then
    error(name .. " sigma must be a finite positive number", 4)
  end
  return sigma
end

local function gaussian_kernel(filter_shape, sigma, name)
  local height, width = validate_filter_shape(filter_shape, name)
  local sigma_y, sigma_x
  if type(sigma) == "table" then
    sigma_y = gaussian_kernel_value(sigma[1] or 1, name)
    sigma_x = gaussian_kernel_value(sigma[2] or sigma[1] or 1, name)
  else
    sigma_y = gaussian_kernel_value(sigma or 1, name)
    sigma_x = sigma_y
  end
  local center_y = (height - 1) / 2
  local center_x = (width - 1) / 2
  local denominator_y = 2 * sigma_y * sigma_y
  local denominator_x = 2 * sigma_x * sigma_x
  local values, total = {}, 0
  for row = 1, height do
    values[row] = {}
    local delta_y = row - 1 - center_y
    for column = 1, width do
      local delta_x = column - 1 - center_x
      local value = math.exp(-(delta_y * delta_y / denominator_y +
        delta_x * delta_x / denominator_x))
      values[row][column] = { { value } }
      total = total + value
    end
  end
  for row = 1, height do
    for column = 1, width do
      values[row][column][1][1] = values[row][column][1][1] / total
    end
  end
  return values
end

local function tile_kernel(graph, kernel, channels, name, dtype)
  local one = tf.constant(graph, 1, name .. "/one", "int32")
  local multiples = pack_int32(graph, { one, one, channels,
    tf.constant(graph, 1, name .. "/one_channel", "int32") },
    name .. "/multiples")
  local desc = graph:new_operation("Tile", name)
  desc:add_input(kernel)
  desc:add_input(multiples)
  desc:set_type("T", dtype)
  desc:set_type("Tmultiples", "int32")
  return desc:finish()
end

local function pad_image(graph, input, paddings, padding, constant_values,
    name, dtype)
  local paddings_op = tf.constant(graph, paddings, name .. "/paddings",
    "int32")
  local desc
  if padding == "CONSTANT" then
    desc = graph:new_operation("PadV2", name)
    desc:add_input(input)
    desc:add_input(paddings_op)
    desc:add_input(tf.constant(graph, constant_values,
      name .. "/constant_value", dtype))
  else
    desc = graph:new_operation("MirrorPad", name)
    desc:add_input(input)
    desc:add_input(paddings_op)
    desc:set_string("mode", padding)
  end
  desc:set_type("T", dtype)
  desc:set_type("Tpaddings", "int32")
  return desc:finish()
end

-- Gaussian blur with tfa.image.gaussian_filter2d-style options.  Inputs are
-- rank-4 NHWC images (or rank-3 HWC when options.rank = 3).
function Image.gaussian_filter2d(graph, input, options)
  options = options or {}
  local name = options.name or "gaussian_filter2d"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" and dtype ~= "float16" then
    error(name .. " requires a floating point input dtype", 3)
  end
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 inputs", 3)
  end
  local padding = string.upper(options.padding or "REFLECT")
  if padding ~= "REFLECT" and padding ~= "SYMMETRIC" and
      padding ~= "CONSTANT" and padding ~= "SAME" and padding ~= "VALID" then
    error(name .. " padding must be REFLECT, SYMMETRIC, CONSTANT, SAME, or VALID",
      3)
  end
  local kernel_values = gaussian_kernel(options.filter_shape, options.sigma,
    name)
  local height, width = validate_filter_shape(options.filter_shape, name)
  local image = input
  if rank == 3 then
    image = tf.expand_dims(graph, input, 0, name .. "/batch", dtype)
  end
  local channels = last_dimension(graph, image, name .. "/channels", dtype)
  local kernel = tf.constant(graph, kernel_values, name .. "/kernel", dtype)
  kernel = tile_kernel(graph, kernel, channels, name .. "/tiled_kernel", dtype)
  local conv_padding = "VALID"
  if padding == "SAME" or padding == "VALID" then
    conv_padding = padding
  else
    local pad_y = math.floor((height - 1) / 2)
    local pad_x = math.floor((width - 1) / 2)
    image = pad_image(graph, image, {
      { 0, 0 }, { pad_y, pad_y }, { pad_x, pad_x }, { 0, 0 },
    }, padding, options.constant_values or 0, name .. "/padded", dtype)
  end
  local output = depthwise_conv(graph, image, kernel, conv_padding,
    name .. "/conv", dtype)
  if rank == 3 then
    output = tf.squeeze(graph, output, 0, name .. "/unbatch", dtype)
  end
  return output
end

local function image_rank(name, options)
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or 4
  if rank ~= 2 and rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-2, rank-3, or rank-4 inputs", 4)
  end
  return rank
end

local function to_4d_image(graph, input, rank, name, dtype)
  if rank == 2 then
    local batched = tf.expand_dims(graph, input, 0, name .. "/batch", dtype)
    return tf.expand_dims(graph, batched, 3, name .. "/channel", dtype)
  end
  if rank == 3 then
    return tf.expand_dims(graph, input, 0, name .. "/batch", dtype)
  end
  return input
end

local function from_4d_image(graph, input, rank, name, dtype)
  if rank == 2 then
    return tf.squeeze(graph, input, { 0, 3 }, name .. "/unbatch", dtype)
  end
  if rank == 3 then
    return tf.squeeze(graph, input, 0, name .. "/unbatch", dtype)
  end
  return input
end

local function apply_projective_transform(graph, image, transforms,
    interpolation, fill_mode, fill_value, output_shape, name, dtype)
  if output_shape == nil then
    local shape = tf.shape(graph, image, name .. "/transform_shape", dtype)
    output_shape = tf.slice(graph, shape, { 1 }, { 2 },
      name .. "/output_shape", "int32")
  else
    output_shape = tf.constant(graph, output_shape, name .. "/output_shape",
      "int32")
  end
  local desc = graph:new_operation("ImageProjectiveTransformV3",
    name .. "/transform")
  desc:add_input(image)
  desc:add_input(transforms)
  desc:add_input(output_shape)
  desc:add_input(tf.constant(graph, fill_value, name .. "/fill_value",
    "float32"))
  desc:set_type("dtype", dtype)
  desc:set_string("interpolation", interpolation)
  desc:set_string("fill_mode", fill_mode)
  return desc:finish()
end

local function random_uniform_scalar(graph, minimum, maximum, name, dtype,
    seed, seed2)
  local desc = graph:new_operation("RandomUniform", name .. "/unit")
  desc:add_input(tf.constant(graph, {}, name .. "/shape", "int32"))
  desc:set_type("dtype", dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", seed2 or 0)
  local unit = desc:finish()
  local scaled = tf.mul(graph, unit, tf.constant(graph, maximum - minimum,
    name .. "/range", dtype), name .. "/scaled", dtype)
  return tf.add(graph, scaled, tf.constant(graph, minimum,
    name .. "/minimum", dtype), name, dtype)
end

local function trig(graph, operation, input, name, dtype)
  local desc = graph:new_operation(operation, name)
  desc:add_input(input)
  desc:set_type("T", dtype)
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

local function extract_image_patches(graph, input, height, width, name, dtype)
  local desc = graph:new_operation("ExtractImagePatches", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("ksizes", { 1, height, width, 1 })
  desc:set_int_list("strides", { 1, 1, 1, 1 })
  desc:set_int_list("rates", { 1, 1, 1, 1 })
  desc:set_string("padding", "VALID")
  return desc:finish()
end

local function compute_dtype(dtype)
  if dtype == "float16" or dtype == "float32" or dtype == "float64" then
    return dtype
  end
  return "float32"
end

-- Median filtering, matching tfa.image.median_filter2d's filter_shape,
-- padding, and constant_values options.  Supports rank-2, rank-3, and rank-4
-- images and both odd and even filter sizes.
function Image.median_filter2d(graph, input, options)
  options = options or {}
  local name = options.name or "median_filter2d"
  local source_dtype = options.dtype or input.dtype or "float32"
  local dtype = compute_dtype(source_dtype)
  local rank = image_rank(name, options)
  local padding = string.upper(options.padding or "REFLECT")
  if padding ~= "REFLECT" and padding ~= "SYMMETRIC" and
      padding ~= "CONSTANT" then
    error(name .. " padding must be REFLECT, SYMMETRIC, or CONSTANT", 3)
  end
  local height, width = validate_filter_shape(options.filter_shape, name, true)
  local area = height * width
  local image = input
  if source_dtype ~= dtype then
    image = tf.cast(graph, input, source_dtype, dtype, name .. "/compute_input")
  end
  image = to_4d_image(graph, image, rank, name .. "/image", dtype)
  local pad_top = math.floor((height - 1) / 2)
  local pad_left = math.floor((width - 1) / 2)
  image = pad_image(graph, image, {
    { 0, 0 },
    { pad_top, height - 1 - pad_top },
    { pad_left, width - 1 - pad_left },
    { 0, 0 },
  }, padding, options.constant_values or 0, name .. "/padded", dtype)
  local patches = extract_image_patches(graph, image, height, width,
    name .. "/patches", dtype)
  local patch_shape = tf.shape(graph, patches, name .. "/patch_shape", dtype)
  local function dimension(index, label)
    return tf.gather(graph, patch_shape, tf.constant(graph, index,
      name .. "/" .. label .. "_index", "int32"), 0,
      name .. "/" .. label, "int32")
  end
  local batch = dimension(0, "batch")
  local rows = dimension(1, "rows")
  local columns = dimension(2, "columns")
  local channels = last_dimension(graph, image, name .. "/channels", dtype)
  local target_shape = pack_int32(graph, {
    batch,
    rows,
    columns,
    tf.constant(graph, area, name .. "/area", "int32"),
    channels,
  }, name .. "/target_shape")
  local grouped = reshape_dynamic(graph, patches, target_shape,
    name .. "/grouped", dtype)
  local transposed = tf.transpose(graph, grouped, { 0, 1, 2, 4, 3 },
    name .. "/channels_last", dtype)
  local top_k = tf.constant(graph, math.floor(area / 2) + 1,
    name .. "/top_k", "int32")
  local desc = graph:new_operation("TopKV2", name .. "/top_values")
  desc:add_input(transposed)
  desc:add_input(top_k)
  desc:set_type("T", dtype)
  desc:set_bool("sorted", true)
  local top = desc:finish()
  local top_values = { oper = top.oper, index = 0,
    name = name .. "/top_values:0", dtype = dtype }
  local floor = math.floor((area + 1) / 2)
  local ceil = math.floor(area / 2) + 1
  local function column(index, label)
    return tf.gather(graph, top_values, tf.constant(graph, index,
      name .. "/" .. label .. "_index", "int32"), 4,
      name .. "/" .. label, dtype)
  end
  local median
  if area % 2 == 1 then
    median = column(floor - 1, "median")
  else
    local lower = column(floor - 1, "lower_median")
    local upper = column(ceil - 1, "upper_median")
    local total = tf.add(graph, lower, upper, name .. "/median_sum", dtype)
    local two = tf.constant(graph, 2, name .. "/two", dtype)
    median = tf.div(graph, total, two, name .. "/median", dtype)
  end
  if source_dtype ~= dtype then
    median = tf.cast(graph, median, dtype, source_dtype, name .. "/output")
  end
  return from_4d_image(graph, median, rank, name, source_dtype)
end

-- Mean filtering, matching tfa.image.mean_filter2d's filter_shape, padding, and
-- constant_values options.  Supports rank-2, rank-3, and rank-4 images.
function Image.mean_filter2d(graph, input, options)
  options = options or {}
  local name = options.name or "mean_filter2d"
  local source_dtype = options.dtype or input.dtype or "float32"
  local dtype = compute_dtype(source_dtype)
  local rank = image_rank(name, options)
  local padding = string.upper(options.padding or "REFLECT")
  if padding ~= "REFLECT" and padding ~= "SYMMETRIC" and
      padding ~= "CONSTANT" then
    error(name .. " padding must be REFLECT, SYMMETRIC, or CONSTANT", 3)
  end
  local height, width = validate_filter_shape(options.filter_shape, name, true)
  local image = input
  if source_dtype ~= dtype then
    image = tf.cast(graph, input, source_dtype, dtype, name .. "/compute_input")
  end
  image = to_4d_image(graph, image, rank, name .. "/image", dtype)
  local pad_top = math.floor((height - 1) / 2)
  local pad_left = math.floor((width - 1) / 2)
  image = pad_image(graph, image, {
    { 0, 0 },
    { pad_top, height - 1 - pad_top },
    { pad_left, width - 1 - pad_left },
    { 0, 0 },
  }, padding, options.constant_values or 0, name .. "/padded", dtype)
  local area = height * width
  local kernel_values = {}
  for row = 1, height do
    kernel_values[row] = {}
    for column = 1, width do
      kernel_values[row][column] = { { 1 / area } }
    end
  end
  local channels = last_dimension(graph, image, name .. "/channels", dtype)
  local kernel = tf.constant(graph, kernel_values, name .. "/kernel", dtype)
  kernel = tile_kernel(graph, kernel, channels, name .. "/tiled_kernel", dtype)
  local output = depthwise_conv(graph, image, kernel, "VALID",
    name .. "/conv", dtype)
  if source_dtype ~= dtype then
    output = tf.cast(graph, output, dtype, source_dtype, name .. "/output")
  end
  return from_4d_image(graph, output, rank, name, source_dtype)
end

-- Sobel edge maps, matching tf.image.sobel_edges.  Inputs are rank-4 NHWC
-- floating point images.  The result has shape [batch, height, width,
-- channels, 2], where the final axis is [dy, dx] for each channel.
function Image.sobel_edges(graph, input, options)
  options = options or {}
  local name = options.name or "sobel_edges"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" then
    error(name .. " requires a float32 or float64 input", 3)
  end
  if options.input_shape ~= nil then
    if type(options.input_shape) ~= "table" or #options.input_shape ~= 4 then
      error(name .. " requires a rank-4 NHWC input", 3)
    end
  end
  local image = input
  if input.dtype ~= nil and input.dtype ~= dtype then
    image = tf.cast(graph, input, input.dtype, dtype, name .. "/input")
  end
  local dx = {
    { -1, 0, 1 },
    { -2, 0, 2 },
    { -1, 0, 1 },
  }
  local dy = {
    { -1, -2, -1 },
    { 0, 0, 0 },
    { 1, 2, 1 },
  }
  local kernel_values = {}
  for row = 1, 3 do
    kernel_values[row] = {}
    for column = 1, 3 do
      kernel_values[row][column] = {
        { dy[row][column], dx[row][column] },
      }
    end
  end
  local padded = pad_image(graph, image, {
    { 0, 0 }, { 1, 1 }, { 1, 1 }, { 0, 0 },
  }, "REFLECT", 0, name .. "/padded", dtype)
  local channels = last_dimension(graph, image, name .. "/channels", dtype)
  local kernel = tf.constant(graph, kernel_values, name .. "/kernel", dtype)
  kernel = tile_kernel(graph, kernel, channels, name .. "/tiled_kernel", dtype)
  local output = depthwise_conv(graph, padded, kernel, "VALID",
    name .. "/conv", dtype)
  local image_shape = tf.shape(graph, image, name .. "/shape", dtype)
  local two = tf.constant(graph, { 2 }, name .. "/two", "int32")
  local shape = tf.concat(graph, { image_shape, two }, 0,
    name .. "/output_shape", "int32")
  return reshape_dynamic(graph, output, shape, name, dtype)
end

local function round_op(graph, input, name, dtype)
  local desc = graph:new_operation("Round", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

-- Adjust image sharpness with the PIL-style 3x3 smoothing kernel, following
-- tfa.image.sharpness.  factor = 1 preserves the image and factor = 0 uses
-- the smoothed interior while keeping the original border.
function Image.sharpness(graph, input, factor, name, options)
  options = options or {}
  name = name or "sharpness"
  if type(factor) ~= "number" or factor ~= factor or factor < 0 or
      factor == math.huge then
    error("sharpness factor must be a finite non-negative number", 3)
  end
  local source_dtype = options.dtype or input.dtype or "float32"
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 inputs", 3)
  end
  local image = to_4d_image(graph, input, rank, name .. "/image",
    source_dtype)
  if source_dtype ~= "float32" then
    image = tf.cast(graph, image, source_dtype, "float32",
      name .. "/compute_input")
  end
  local kernel_values = {}
  for row = 1, 3 do
    kernel_values[row] = {}
    for column = 1, 3 do
      local value = 1 / 13
      if row == 2 and column == 2 then value = 5 / 13 end
      kernel_values[row][column] = { { value } }
    end
  end
  local channels = last_dimension(graph, image, name .. "/channels", "float32")
  local kernel = tf.constant(graph, kernel_values, name .. "/kernel",
    "float32")
  kernel = tile_kernel(graph, kernel, channels, name .. "/tiled_kernel",
    "float32")
  local smoothed = depthwise_conv(graph, image, kernel, "VALID",
    name .. "/conv", "float32")
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local mask = tf.add(graph, tf.mul(graph, smoothed, zero,
    name .. "/mask_base", "float32"), one, name .. "/mask", "float32")
  local paddings = { { 0, 0 }, { 1, 1 }, { 1, 1 }, { 0, 0 } }
  local padded_mask = tf.pad(graph, mask, paddings, "CONSTANT",
    name .. "/padded_mask", "float32")
  local padded_smoothed = tf.pad(graph, smoothed, paddings, "CONSTANT",
    name .. "/padded_smoothed", "float32")
  local interior = tf.equal(graph, padded_mask, one,
    name .. "/interior", "float32")
  local result = tf.where(graph, interior, padded_smoothed, image,
    name .. "/result", "float32")
  local blended
  if factor == 0 then
    blended = result
  elseif factor == 1 then
    blended = tf.add(graph, image, zero, name .. "/identity", "float32")
  else
    local difference = tf.sub(graph, image, result, name .. "/difference",
      "float32")
    blended = tf.add(graph, result, tf.mul(graph, difference,
      tf.constant(graph, factor, name .. "/factor", "float32"),
      name .. "/scaled_difference", "float32"), name .. "/blended", "float32")
    if factor < 1 then
      blended = round_op(graph, blended, name .. "/rounded", "float32")
    else
      blended = round_op(graph, tf.clip_by_value(graph, blended, 0, 255,
        name .. "/clipped", "float32"), name .. "/rounded", "float32")
    end
  end
  if source_dtype ~= "float32" then
    blended = tf.cast(graph, blended, "float32", source_dtype,
      name .. "/output")
  end
  return from_4d_image(graph, blended, rank, name, source_dtype)
end

Image.Sharpness = Image.sharpness

-- Blend two same-shaped image tensors, following tfa.image.blend.  Factors
-- between 0 and 1 interpolate, factors above 1 extrapolate and clip to 0..255.
function Image.blend(graph, image1, image2, factor, name)
  name = name or "blend"
  if type(factor) ~= "number" or factor ~= factor or factor < 0 or
      factor == math.huge then
    error("blend factor must be a finite non-negative number", 3)
  end
  local dtype = image1.dtype or image2.dtype or "float32"
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  if factor == 0 then
    return tf.add(graph, image1, zero, name, dtype)
  end
  if factor == 1 then
    return tf.add(graph, image2, zero, name, dtype)
  end
  local first = tf.cast(graph, image1, image1.dtype or dtype, "float32",
    name .. "/first")
  local second = tf.cast(graph, image2, image2.dtype or dtype, "float32",
    name .. "/second")
  local difference = tf.sub(graph, second, first, name .. "/difference",
    "float32")
  local blended = tf.add(graph, first, tf.mul(graph, difference,
    tf.constant(graph, factor, name .. "/factor", "float32"),
    name .. "/scaled_difference", "float32"), name .. "/blended", "float32")
  if factor < 1 then
    return round_op(graph, blended, name, "float32")
  end
  blended = tf.clip_by_value(graph, blended, 0, 255, name .. "/clipped",
    "float32")
  return round_op(graph, blended, name, "float32")
end

Image.Blend = Image.blend

-- Translate rank-2, rank-3, or rank-4 images with nearest or bilinear
-- interpolation, following tfa.image.translate.  A single translation may be
-- shared by a rank-4 batch, or one [dx, dy] pair may be supplied per image.
function Image.translate(graph, input, translations, options)
  options = options or {}
  local name = options.name or "translate"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 2 and rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-2, rank-3, or rank-4 inputs", 3)
  end
  if type(translations) ~= "table" then
    error(name .. " requires a [dx, dy] translation or a list of pairs", 3)
  end
  local pairs
  if type(translations[1]) == "number" then
    pairs = { translations }
  else
    pairs = translations
  end
  if #pairs == 0 then
    error(name .. " requires at least one [dx, dy] translation", 3)
  end
  local rows = {}
  for index, pair in ipairs(pairs) do
    if type(pair) ~= "table" or #pair ~= 2 or
        type(pair[1]) ~= "number" or type(pair[2]) ~= "number" or
        pair[1] ~= pair[1] or pair[2] ~= pair[2] or
        pair[1] == math.huge or pair[1] == -math.huge or
        pair[2] == math.huge or pair[2] == -math.huge then
      error(name .. " translations must be finite [dx, dy] pairs", 3)
    end
    rows[index] = { 1, 0, -pair[1], 0, 1, -pair[2], 0, 0 }
  end
  local fill_value = options.fill_value or 0
  if type(fill_value) ~= "number" or fill_value ~= fill_value or
      fill_value == math.huge or fill_value == -math.huge then
    error(name .. " fill_value must be a finite number", 3)
  end
  local interpolation = string.upper(options.interpolation or "nearest")
  if interpolation ~= "NEAREST" and interpolation ~= "BILINEAR" then
    error(name .. " interpolation must be 'nearest' or 'bilinear'", 3)
  end
  local fill_mode = string.upper(options.fill_mode or "constant")
  if fill_mode ~= "CONSTANT" and fill_mode ~= "REFLECT" and
      fill_mode ~= "WRAP" and fill_mode ~= "NEAREST" then
    error(name .. " fill_mode must be constant, reflect, wrap, or nearest", 3)
  end
  local image = to_4d_image(graph, input, rank, name .. "/image", dtype)
  local transforms = tf.constant(graph, rows, name .. "/transforms", "float32")
  local output = apply_projective_transform(graph, image, transforms,
    interpolation, fill_mode, fill_value, nil, name, dtype)
  return from_4d_image(graph, output, rank, name, dtype)
end

Image.Translate = Image.translate

local function validate_transform_mode(interpolation, fill_mode, name)
  if interpolation ~= "NEAREST" and interpolation ~= "BILINEAR" then
    error(name .. " interpolation must be 'nearest' or 'bilinear'", 3)
  end
  if fill_mode ~= "CONSTANT" and fill_mode ~= "REFLECT" and
      fill_mode ~= "WRAP" and fill_mode ~= "NEAREST" then
    error(name .. " fill_mode must be constant, reflect, wrap, or nearest", 3)
  end
end

-- Apply explicit projective transforms, following tfa.image.transform.  A
-- transform row is [a0, a1, a2, b0, b1, b2, c0, c1] and maps output
-- coordinates back into the input image.
function Image.transform(graph, input, transforms, options)
  options = options or {}
  local name = options.name or "transform"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 2 and rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-2, rank-3, or rank-4 inputs", 3)
  end
  if type(transforms) ~= "table" or #transforms == 0 then
    error(name .. " requires a transform vector or a list of transform rows", 3)
  end
  local rows
  if type(transforms[1]) == "number" then
    rows = { transforms }
  else
    rows = transforms
  end
  for _, row in ipairs(rows) do
    if type(row) ~= "table" or #row ~= 8 then
      error(name .. " transform rows must contain eight numbers", 3)
    end
    for _, value in ipairs(row) do
      if type(value) ~= "number" or value ~= value or
          value == math.huge or value == -math.huge then
        error(name .. " transform entries must be finite numbers", 3)
      end
    end
  end
  local interpolation = string.upper(options.interpolation or "nearest")
  local fill_mode = string.upper(options.fill_mode or "constant")
  validate_transform_mode(interpolation, fill_mode, name)
  local fill_value = options.fill_value or 0
  if type(fill_value) ~= "number" or fill_value ~= fill_value or
      fill_value == math.huge or fill_value == -math.huge then
    error(name .. " fill_value must be a finite number", 3)
  end
  local output_shape = options.output_shape
  if output_shape ~= nil then
    if type(output_shape) ~= "table" or #output_shape ~= 2 then
      error(name .. " output_shape must be {height, width}", 3)
    end
    for _, value in ipairs(output_shape) do
      if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
        error(name .. " output_shape entries must be positive integers", 3)
      end
    end
  end
  local image = to_4d_image(graph, input, rank, name .. "/image", dtype)
  local transform_tensor = tf.constant(graph, rows, name .. "/transforms",
    "float32")
  local output = apply_projective_transform(graph, image, transform_tensor,
    interpolation, fill_mode, fill_value, output_shape, name, dtype)
  return from_4d_image(graph, output, rank, name, dtype)
end

Image.Transform = Image.transform

-- Rotate rank-2, rank-3, or rank-4 images counterclockwise by radians,
-- following tfa.image.rotate.  A scalar angle applies to the whole input; a
-- list supplies one angle per batch image.
function Image.rotate(graph, input, angles, options)
  options = options or {}
  local name = options.name or "rotate"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 2 and rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-2, rank-3, or rank-4 inputs", 3)
  end
  local values
  if type(angles) == "number" then
    values = { angles }
  elseif type(angles) == "table" and #angles > 0 then
    values = angles
  else
    error(name .. " requires an angle or a non-empty list of angles", 3)
  end
  for _, angle in ipairs(values) do
    if type(angle) ~= "number" or angle ~= angle or
        angle == math.huge or angle == -math.huge then
      error(name .. " angles must be finite numbers in radians", 3)
    end
  end
  local interpolation = string.upper(options.interpolation or "nearest")
  local fill_mode = string.upper(options.fill_mode or "constant")
  validate_transform_mode(interpolation, fill_mode, name)
  local fill_value = options.fill_value or 0
  if type(fill_value) ~= "number" or fill_value ~= fill_value or
      fill_value == math.huge or fill_value == -math.huge then
    error(name .. " fill_value must be a finite number", 3)
  end
  local image = to_4d_image(graph, input, rank, name .. "/image", dtype)
  local shape = tf.shape(graph, image, name .. "/shape", dtype)
  local function dimension(index, label)
    return tf.cast(graph, tf.gather(graph, shape,
      tf.constant(graph, index, name .. "/" .. label .. "_index", "int32"), 0,
      name .. "/" .. label, "int32"), "int32", "float32",
      name .. "/" .. label .. "_float")
  end
  local height = dimension(1, "height")
  local width = dimension(2, "width")
  local one = tf.constant(graph, 1, name .. "/one", "float32")
  local two = tf.constant(graph, 2, name .. "/two", "float32")
  local zero = tf.constant(graph, 0, name .. "/zero", "float32")
  local negative_one = tf.constant(graph, -1, name .. "/negative_one",
    "float32")
  local width_minus_one = tf.sub(graph, width, one,
    name .. "/width_minus_one", "float32")
  local height_minus_one = tf.sub(graph, height, one,
    name .. "/height_minus_one", "float32")
  local rows = {}
  for index, angle in ipairs(values) do
    local cosine = tf.constant(graph, math.cos(angle),
      name .. "/cos_" .. index, "float32")
    local sine = tf.constant(graph, math.sin(angle),
      name .. "/sin_" .. index, "float32")
    local negative_sine = tf.mul(graph, negative_one, sine,
      name .. "/negative_sine_" .. index, "float32")
    local x_offset = tf.div(graph, tf.sub(graph, width_minus_one,
      tf.sub(graph, tf.mul(graph, cosine, width_minus_one,
        name .. "/cos_width_" .. index, "float32"), tf.mul(graph, sine,
        height_minus_one, name .. "/sin_height_" .. index, "float32"),
        name .. "/rotated_width_" .. index, "float32"),
      name .. "/width_delta_" .. index, "float32"), two,
      name .. "/x_offset_" .. index, "float32")
    local y_offset = tf.div(graph, tf.sub(graph, height_minus_one,
      tf.add(graph, tf.mul(graph, sine, width_minus_one,
        name .. "/sin_width_" .. index, "float32"), tf.mul(graph, cosine,
        height_minus_one, name .. "/cos_height_" .. index, "float32"),
        name .. "/rotated_height_" .. index, "float32"),
      name .. "/height_delta_" .. index, "float32"), two,
      name .. "/y_offset_" .. index, "float32")
    rows[index] = tf.stack(graph, {
      cosine, negative_sine, x_offset, sine, cosine, y_offset, zero, zero,
    }, 0, name .. "/row_" .. index, "float32")
  end
  local transforms
  if #rows == 1 then
    transforms = tf.reshape(graph, rows[1], { 1, 8 },
      name .. "/transforms", "float32")
  else
    transforms = tf.stack(graph, rows, 0, name .. "/transforms", "float32")
  end
  local output = apply_projective_transform(graph, image, transforms,
    interpolation, fill_mode, fill_value, nil, name, dtype)
  return from_4d_image(graph, output, rank, name, dtype)
end

Image.Rotate = Image.rotate

-- Random HSV adjustment in YIQ space, following tfa.image.random_hsv_in_yiq.
-- The image is adjusted with a hue delta in [-max_delta_hue, max_delta_hue]
-- radians and saturation/value scales drawn from the supplied ranges.
function Image.random_hsv_in_yiq(graph, input, options)
  options = options or {}
  local name = options.name or "random_hsv_in_yiq"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" then
    error(name .. " requires a float32 or float64 input", 3)
  end
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 RGB inputs", 3)
  end
  if type(options.input_shape) == "table" and
      options.input_shape[#options.input_shape] ~= 3 then
    error(name .. " requires a last dimension of 3", 3)
  end
  local max_delta_hue = options.max_delta_hue or 0
  local lower_saturation = options.lower_saturation or 1
  local upper_saturation = options.upper_saturation or 1
  local lower_value = options.lower_value or 1
  local upper_value = options.upper_value or 1
  local function nonnegative(value, label)
    if type(value) ~= "number" or value ~= value or value < 0 or
        value == math.huge then
      error(name .. " " .. label .. " must be a finite non-negative number", 3)
    end
    return value
  end
  nonnegative(max_delta_hue, "max_delta_hue")
  nonnegative(lower_saturation, "lower_saturation")
  nonnegative(upper_saturation, "upper_saturation")
  nonnegative(lower_value, "lower_value")
  nonnegative(upper_value, "upper_value")
  if lower_saturation > upper_saturation then
    error(name .. " lower_saturation must not exceed upper_saturation", 3)
  end
  if lower_value > upper_value then
    error(name .. " lower_value must not exceed upper_value", 3)
  end
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local negative_one = tf.constant(graph, -1, name .. "/negative_one", dtype)
  local delta_hue
  if max_delta_hue == 0 then
    delta_hue = zero
  else
    delta_hue = random_uniform_scalar(graph, -max_delta_hue, max_delta_hue,
      name .. "/delta_hue", dtype, options.seed, options.seed2)
  end
  local saturation
  if lower_saturation == upper_saturation then
    saturation = tf.constant(graph, lower_saturation,
      name .. "/saturation", dtype)
  else
    saturation = random_uniform_scalar(graph, lower_saturation,
      upper_saturation, name .. "/saturation", dtype, options.seed,
      options.seed2)
  end
  local value
  if lower_value == upper_value then
    value = tf.constant(graph, lower_value, name .. "/value", dtype)
  else
    value = random_uniform_scalar(graph, lower_value, upper_value,
      name .. "/value", dtype, options.seed, options.seed2)
  end
  local cosine = trig(graph, "Cos", delta_hue, name .. "/cos", dtype)
  local sine = trig(graph, "Sin", delta_hue, name .. "/sin", dtype)
  local scaled = tf.mul(graph, value, saturation, name .. "/scaled", dtype)
  local vsu = tf.mul(graph, scaled, cosine, name .. "/vsu", dtype)
  local vsw = tf.mul(graph, scaled, sine, name .. "/vsw", dtype)
  local negative_vsw = tf.mul(graph, negative_one, vsw,
    name .. "/negative_vsw", dtype)
  local row_one = tf.stack(graph, { value, zero, zero }, 0,
    name .. "/row_one", dtype)
  local row_two = tf.stack(graph, { zero, vsu, vsw }, 0,
    name .. "/row_two", dtype)
  local row_three = tf.stack(graph, { zero, negative_vsw, vsu }, 0,
    name .. "/row_three", dtype)
  local hsv = tf.stack(graph, { row_one, row_two, row_three }, 0,
    name .. "/hsv", dtype)
  local yiq = tf.constant(graph, {
    { 0.299, 0.596, 0.211 },
    { 0.587, -0.274, -0.523 },
    { 0.114, -0.322, 0.312 },
  }, name .. "/yiq", dtype)
  local yiq_inverse = tf.constant(graph, {
    { 1, 1, 1 },
    { 0.95617069, -0.2726886, -1.103744 },
    { 0.62143257, -0.64681324, 1.70062309 },
  }, name .. "/yiq_inverse", dtype)
  local transform = tf.matmul(graph, tf.matmul(graph, yiq, hsv,
    name .. "/yiq_hsv", dtype), yiq_inverse, name .. "/transform", dtype)
  local flat = tf.reshape(graph, input, { -1, 3 }, name .. "/flat", dtype)
  local transformed = tf.matmul(graph, flat, transform,
    name .. "/transformed_flat", dtype)
  local output_shape = tf.shape(graph, input, name .. "/input_shape", dtype)
  return reshape_dynamic(graph, transformed, output_shape, name, dtype)
end

Image.RandomHSVInYIQ = Image.random_hsv_in_yiq

local function range_int32(graph, limit, name)
  local desc = graph:new_operation("Range", name)
  desc:add_input(tf.constant(graph, 0, name .. "/start", "int32"))
  desc:add_input(limit)
  desc:add_input(tf.constant(graph, 1, name .. "/delta", "int32"))
  desc:set_type("Tidx", "int32")
  return desc:finish()
end

local function tile_dynamic(graph, input, multiples, name, dtype)
  local values = {}
  for index, value in ipairs(multiples) do
    if type(value) == "number" then
      values[index] = tf.constant(graph, value,
        name .. "/multiple_" .. index, "int32")
    else
      values[index] = value
    end
  end
  local desc = graph:new_operation("Tile", name)
  desc:add_input(input)
  desc:add_input(pack_int32(graph, values, name .. "/multiples"))
  desc:set_type("T", dtype)
  desc:set_type("Tmultiples", "int32")
  return desc:finish()
end

local function random_uniform_vector(graph, shape, name, dtype, seed, seed2)
  local desc = graph:new_operation("RandomUniform", name)
  desc:add_input(shape)
  desc:set_type("dtype", dtype)
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", seed2 or 0)
  return desc:finish()
end

local function floor_float(graph, input, name, dtype)
  local desc = graph:new_operation("Floor", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

local function cutout_mask(graph, images, mask_size, center_y, center_x,
    constant_values, name, dtype)
  local shape = tf.shape(graph, images, name .. "/shape", dtype)
  local function dimension(index, label)
    return tf.gather(graph, shape,
      tf.constant(graph, index, name .. "/" .. label .. "_index", "int32"), 0,
      name .. "/" .. label, "int32")
  end
  local height = dimension(1, "height")
  local width = dimension(2, "width")
  local channels = dimension(3, "channels")
  local half_h = math.floor(mask_size[1] / 2)
  local half_w = math.floor(mask_size[2] / 2)
  local zero_int = tf.constant(graph, 0, name .. "/zero_int", "int32")
  local half_h_op = tf.constant(graph, half_h, name .. "/half_h", "int32")
  local half_w_op = tf.constant(graph, half_w, name .. "/half_w", "int32")
  local lower_y = tf.maximum(graph, tf.sub(graph, center_y, half_h_op,
    name .. "/lower_y_raw", "int32"), zero_int, name .. "/lower_y", "int32")
  local upper_y = tf.minimum(graph, tf.add(graph, center_y, half_h_op,
    name .. "/upper_y_raw", "int32"), height, name .. "/upper_y", "int32")
  local lower_x = tf.maximum(graph, tf.sub(graph, center_x, half_w_op,
    name .. "/lower_x_raw", "int32"), zero_int, name .. "/lower_x", "int32")
  local upper_x = tf.minimum(graph, tf.add(graph, center_x, half_w_op,
    name .. "/upper_x_raw", "int32"), width, name .. "/upper_x", "int32")
  local lower_y_4d = tf.reshape(graph, lower_y, { -1, 1, 1, 1 },
    name .. "/lower_y_4d", "int32")
  local upper_y_4d = tf.reshape(graph, upper_y, { -1, 1, 1, 1 },
    name .. "/upper_y_4d", "int32")
  local lower_x_4d = tf.reshape(graph, lower_x, { -1, 1, 1, 1 },
    name .. "/lower_x_4d", "int32")
  local upper_x_4d = tf.reshape(graph, upper_x, { -1, 1, 1, 1 },
    name .. "/upper_x_4d", "int32")
  local y = tf.reshape(graph, range_int32(graph, height, name .. "/y_range"),
    { 1, -1, 1, 1 }, name .. "/y", "int32")
  local x = tf.reshape(graph, range_int32(graph, width, name .. "/x_range"),
    { 1, 1, -1, 1 }, name .. "/x", "int32")
  local inside_y = tf.logical_and(graph, tf.greater_equal(graph, y, lower_y_4d,
    name .. "/inside_y_start", "int32"), tf.less(graph, y, upper_y_4d,
    name .. "/inside_y_end", "int32"), name .. "/inside_y")
  local inside_x = tf.logical_and(graph, tf.greater_equal(graph, x, lower_x_4d,
    name .. "/inside_x_start", "int32"), tf.less(graph, x, upper_x_4d,
    name .. "/inside_x_end", "int32"), name .. "/inside_x")
  local mask = tf.logical_and(graph, inside_y, inside_x, name .. "/mask")
  mask = tile_dynamic(graph, mask, { 1, 1, 1, channels }, name .. "/mask_tile",
    "bool")
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local fill = tf.add(graph, tf.mul(graph, images, zero, name .. "/fill_base",
    dtype), tf.constant(graph, constant_values, name .. "/fill_value", dtype),
    name .. "/fill", dtype)
  return tf.where(graph, mask, fill, images, name .. "/output", dtype)
end

local function cutout_args(offset)
  if type(offset) == "table" and type(offset[1]) == "number" then
    return { offset }, true
  end
  return offset, false
end

-- Apply a rectangular cutout mask with an explicit center offset per image,
-- following tfa.image.cutout.  Images must be rank-4 NHWC.
function Image.cutout(graph, images, mask_size, offset, options)
  options = options or {}
  local name = options.name or "cutout"
  local dtype = options.dtype or images.dtype or "float32"
  if type(mask_size) ~= "table" or #mask_size ~= 2 then
    error(name .. " requires mask_size = {height, width}", 3)
  end
  for _, value in ipairs(mask_size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 2 or
        value % 2 ~= 0 then
      error(name .. " mask dimensions must be positive even integers", 3)
    end
  end
  local rows, single = cutout_args(offset or { 0, 0 })
  if type(rows) ~= "table" or #rows == 0 then
    error(name .. " offset must be a pair or a list of pairs", 3)
  end
  local values = {}
  for index, pair in ipairs(rows) do
    if type(pair) ~= "table" or #pair ~= 2 or
        type(pair[1]) ~= "number" or type(pair[2]) ~= "number" or
        pair[1] % 1 ~= 0 or pair[2] % 1 ~= 0 then
      error(name .. " offsets must be integer [height, width] pairs", 3)
    end
    values[index] = pair
  end
  local constant_values = options.constant_values or 0
  if type(constant_values) ~= "number" or constant_values ~= constant_values
      or constant_values == math.huge or constant_values == -math.huge then
    error(name .. " constant_values must be a finite number", 3)
  end
  if type(images.dtype) == "string" and not images.dtype:match("^float") then
    error(name .. " currently supports floating point images", 3)
  end
  local offset_tensor = tf.constant(graph, values, name .. "/offsets", "int32")
  local center_y = tf.gather(graph, offset_tensor,
    tf.constant(graph, 0, name .. "/center_height_index", "int32"), 1,
    name .. "/center_y", "int32")
  local center_x = tf.gather(graph, offset_tensor,
    tf.constant(graph, 1, name .. "/center_width_index", "int32"), 1,
    name .. "/center_x", "int32")
  if single then
    local shape = tf.shape(graph, images, name .. "/batch_shape", dtype)
    local batch = tf.gather(graph, shape,
      tf.constant(graph, 0, name .. "/batch_index", "int32"), 0,
      name .. "/batch", "int32")
    center_y = tile_dynamic(graph, center_y, { batch }, name .. "/center_y_tile",
      "int32")
    center_x = tile_dynamic(graph, center_x, { batch }, name .. "/center_x_tile",
      "int32")
  end
  return cutout_mask(graph, images, mask_size, center_y, center_x,
    constant_values, name, dtype)
end

Image.Cutout = Image.cutout

local function random_center(graph, image_dimension, mask_dimension, batch,
    name, seed, seed2)
  local half = math.floor(mask_dimension / 2)
  local half_op = tf.constant(graph, half, name .. "/half", "int32")
  local upper = tf.maximum(graph, tf.sub(graph, image_dimension, half_op,
    name .. "/upper_raw", "int32"), tf.add(graph, half_op,
    tf.constant(graph, 1, name .. "/one", "int32"), name .. "/lower_bound",
    "int32"), name .. "/upper", "int32")
  local span = tf.maximum(graph, tf.sub(graph, upper, half_op,
    name .. "/span_raw", "int32"), tf.constant(graph, 1, name .. "/span_one",
    "int32"), name .. "/span", "int32")
  local shape = pack_int32(graph, { batch }, name .. "/batch_shape")
  local unit = random_uniform_vector(graph, shape, name .. "/unit", "float32",
    seed, seed2)
  local scaled = tf.mul(graph, unit, tf.cast(graph, span, "int32", "float32",
    name .. "/span_float"), name .. "/scaled", "float32")
  local offset = tf.cast(graph, floor_float(graph, scaled, name .. "/floor",
    "float32"), "float32", "int32", name .. "/offset")
  return tf.add(graph, offset, half_op, name, "int32")
end

-- Apply a cutout mask at independently sampled per-image centers, following
-- tfa.image.random_cutout.  Images must be rank-4 NHWC.
function Image.random_cutout(graph, images, mask_size, options)
  options = options or {}
  local name = options.name or "random_cutout"
  local dtype = options.dtype or images.dtype or "float32"
  if type(mask_size) ~= "table" or #mask_size ~= 2 then
    error(name .. " requires mask_size = {height, width}", 3)
  end
  for _, value in ipairs(mask_size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 2 or
        value % 2 ~= 0 then
      error(name .. " mask dimensions must be positive even integers", 3)
    end
  end
  local constant_values = options.constant_values or 0
  if type(constant_values) ~= "number" or constant_values ~= constant_values
      or constant_values == math.huge or constant_values == -math.huge then
    error(name .. " constant_values must be a finite number", 3)
  end
  local shape = tf.shape(graph, images, name .. "/image_shape", dtype)
  local batch = tf.gather(graph, shape,
    tf.constant(graph, 0, name .. "/batch_dim_index", "int32"), 0,
    name .. "/batch_size", "int32")
  local height = tf.gather(graph, shape,
    tf.constant(graph, 1, name .. "/height_dim_index", "int32"), 0,
    name .. "/image_height", "int32")
  local width = tf.gather(graph, shape,
    tf.constant(graph, 2, name .. "/width_dim_index", "int32"), 0,
    name .. "/image_width", "int32")
  local center_y = random_center(graph, height, mask_size[1], batch,
    name .. "/center_y", options.seed, options.seed2)
  local center_x = random_center(graph, width, mask_size[2], batch,
    name .. "/center_x", options.seed, options.seed2)
  return cutout_mask(graph, images, mask_size, center_y, center_x,
    constant_values, name, dtype)
end

Image.RandomCutout = Image.random_cutout

local function numeric_or_tensor(graph, value, name, dtype)
  if type(value) == "number" then
    return tf.constant(graph, value, name, dtype)
  end
  return tf.cast(graph, value, value.dtype or dtype, dtype, name)
end

-- Adjust hue, saturation, and value in YIQ space, following
-- tfa.image.adjust_hsv_in_yiq.  delta_hue is in radians and the scale factors
-- are finite positive numbers or scalar graph tensors.
function Image.adjust_hsv_in_yiq(graph, input, delta_hue, scale_saturation,
    scale_value, options)
  options = options or {}
  local name = options.name or "adjust_hsv_in_yiq"
  local dtype = options.dtype or input.dtype or "float32"
  if dtype ~= "float32" and dtype ~= "float64" then
    error(name .. " requires a float32 or float64 input", 3)
  end
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 RGB inputs", 3)
  end
  if type(options.input_shape) == "table" and
      options.input_shape[#options.input_shape] ~= 3 then
    error(name .. " requires a last dimension of 3", 3)
  end
  local delta = numeric_or_tensor(graph, delta_hue,
    name .. "/delta_hue", dtype)
  local saturation = numeric_or_tensor(graph, scale_saturation,
    name .. "/scale_saturation", dtype)
  local value = numeric_or_tensor(graph, scale_value,
    name .. "/scale_value", dtype)
  local cosine = trig(graph, "Cos", delta, name .. "/cos", dtype)
  local sine = trig(graph, "Sin", delta, name .. "/sin", dtype)
  local scaled = tf.mul(graph, value, saturation, name .. "/scaled", dtype)
  local vsu = tf.mul(graph, scaled, cosine, name .. "/vsu", dtype)
  local vsw = tf.mul(graph, scaled, sine, name .. "/vsw", dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local negative_one = tf.constant(graph, -1, name .. "/negative_one", dtype)
  local row_one = tf.stack(graph, { value, zero, zero }, 0,
    name .. "/row_one", dtype)
  local row_two = tf.stack(graph, { zero, vsu, vsw }, 0,
    name .. "/row_two", dtype)
  local row_three = tf.stack(graph, { zero, tf.mul(graph, negative_one, vsw,
    name .. "/negative_vsw", dtype), vsu }, 0, name .. "/row_three", dtype)
  local hsv = tf.stack(graph, { row_one, row_two, row_three }, 0,
    name .. "/hsv", dtype)
  local yiq = tf.constant(graph, {
    { 0.299, 0.596, 0.211 },
    { 0.587, -0.274, -0.523 },
    { 0.114, -0.322, 0.312 },
  }, name .. "/yiq", dtype)
  local yiq_inverse = tf.constant(graph, {
    { 1, 1, 1 },
    { 0.95617069, -0.2726886, -1.103744 },
    { 0.62143257, -0.64681324, 1.70062309 },
  }, name .. "/yiq_inverse", dtype)
  local transform = tf.matmul(graph, tf.matmul(graph, yiq, hsv,
    name .. "/yiq_hsv", dtype), yiq_inverse, name .. "/transform", dtype)
  local flat = tf.reshape(graph, input, { -1, 3 }, name .. "/flat", dtype)
  local transformed = tf.matmul(graph, flat, transform,
    name .. "/transformed_flat", dtype)
  local output_shape = tf.shape(graph, input, name .. "/input_shape", dtype)
  return reshape_dynamic(graph, transformed, output_shape, name, dtype)
end

Image.AdjustHSVInYIQ = Image.adjust_hsv_in_yiq

local function rows_tensor(graph, transforms, name)
  if type(transforms) ~= "table" or #transforms == 0 then
    error(name .. " requires a non-empty transform list", 3)
  end
  if type(transforms[1]) == "number" then
    if #transforms ~= 8 then
      error(name .. " transform vectors must contain eight numbers", 3)
    end
    return tf.constant(graph, { transforms }, name .. "/rows", "float32")
  end
  for _, row in ipairs(transforms) do
    if type(row) ~= "table" or #row ~= 8 then
      error(name .. " transform rows must contain eight numbers", 3)
    end
  end
  return tf.constant(graph, transforms, name .. "/rows", "float32")
end

local function flat_to_matrices(graph, rows, name)
  local zeros = tf.mul(graph, rows, tf.constant(graph, 0, name .. "/zero",
    "float32"), name .. "/zeros", "float32")
  local ones = tf.add(graph, zeros, tf.constant(graph, 1, name .. "/one",
    "float32"), name .. "/ones", "float32")
  local last_column = tf.slice(graph, ones, { 0, 0 }, { -1, 1 },
    name .. "/last_column", "float32")
  local extended = tf.concat(graph, { rows, last_column }, 1,
    name .. "/extended", "float32")
  return tf.reshape(graph, extended, { -1, 3, 3 }, name .. "/matrices",
    "float32")
end

local function batch_matmul(graph, a, b, name)
  local desc = graph:new_operation("BatchMatMulV2", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", "float32")
  desc:set_bool("adj_x", false)
  desc:set_bool("adj_y", false)
  return desc:finish()
end

-- Compose projective transform rows, following tfa.image.compose_transforms.
-- Each item may be an eight-number vector or a matrix of eight-number rows.
function Image.compose_transforms(graph, transforms, options)
  options = options or {}
  local name = options.name or "compose_transforms"
  if type(transforms) ~= "table" or #transforms == 0 then
    error(name .. " requires a non-empty list of transforms", 3)
  end
  local composed
  for index, value in ipairs(transforms) do
    local rows = rows_tensor(graph, value, name .. "/transform_" .. index)
    local matrices = flat_to_matrices(graph, rows,
      name .. "/matrices_" .. index)
    if composed == nil then
      composed = matrices
    else
      composed = batch_matmul(graph, composed, matrices,
        name .. "/composed_" .. index)
    end
  end
  local flat = tf.reshape(graph, composed, { -1, 9 }, name .. "/flat",
    "float32")
  local linear = tf.slice(graph, flat, { 0, 0 }, { -1, 8 },
    name .. "/linear", "float32")
  local scale = tf.slice(graph, flat, { 0, 8 }, { -1, 1 },
    name .. "/scale", "float32")
  return tf.div(graph, linear, scale, name, "float32")
end

Image.ComposeTransforms = Image.compose_transforms

-- Convert angles in radians to projective transform rows, following
-- tfa.image.angles_to_projective_transforms.
function Image.angles_to_projective_transforms(graph, angles, image_height,
    image_width, options)
  options = options or {}
  local name = options.name or "angles_to_projective_transforms"
  if type(image_height) ~= "number" or image_height <= 0 or
      type(image_width) ~= "number" or image_width <= 0 then
    error(name .. " requires positive image dimensions", 3)
  end
  local values = angles
  if type(angles) == "number" then values = { angles } end
  if type(values) ~= "table" or #values == 0 then
    error(name .. " requires an angle or list of angles", 3)
  end
  local rows = {}
  for index, angle in ipairs(values) do
    if type(angle) ~= "number" or angle ~= angle or angle == math.huge or
        angle == -math.huge then
      error(name .. " angles must be finite numbers", 3)
    end
    local cosine = math.cos(angle)
    local sine = math.sin(angle)
    local x_offset = ((image_width - 1) - (cosine * (image_width - 1) -
      sine * (image_height - 1))) / 2
    local y_offset = ((image_height - 1) - (sine * (image_width - 1) +
      cosine * (image_height - 1))) / 2
    rows[index] = { cosine, -sine, x_offset, sine, cosine, y_offset, 0, 0 }
  end
  return tf.constant(graph, rows, name, "float32")
end

Image.AnglesToProjectiveTransforms = Image.angles_to_projective_transforms

local function image_dimension(graph, tensor, index, name, dtype)
  local shape = tf.shape(graph, tensor, name .. "/shape", dtype)
  return tf.gather(graph, shape,
    tf.constant(graph, index, name .. "/index", "int32"), 0, name, "int32")
end

-- Warp an image with a dense per-pixel flow field, following
-- tfa.image.dense_image_warp.  Flow is [batch, height, width, 2] and uses
-- (row, column) offsets from output to input coordinates.
function Image.dense_image_warp(graph, image, flow, options)
  options = options or {}
  local name = options.name or "dense_image_warp"
  local dtype = options.dtype or image.dtype or "float32"
  local flow_dtype = flow.dtype or dtype
  local batch = image_dimension(graph, image, 0, name .. "/batch", dtype)
  local height = image_dimension(graph, image, 1, name .. "/height", dtype)
  local width = image_dimension(graph, image, 2, name .. "/width", dtype)
  local channels = image_dimension(graph, image, 3, name .. "/channels", dtype)
  local img_dtype = image.dtype or dtype
  local y_range = tf.reshape(graph, range_int32(graph, height,
    name .. "/y_range"), { -1, 1 }, name .. "/y", "int32")
  local x_range = tf.reshape(graph, range_int32(graph, width,
    name .. "/x_range"), { 1, -1 }, name .. "/x", "int32")
  local zero_int = tf.constant(graph, 0, name .. "/zero_int", "int32")
  local zeros = tf.mul(graph, y_range, zero_int, name .. "/zeros", "int32")
  local ones = tf.add(graph, tf.mul(graph, x_range, zero_int,
    name .. "/x_zeros", "int32"), tf.constant(graph, 1, name .. "/one",
    "int32"), name .. "/ones", "int32")
  local grid_y = tf.mul(graph, ones, y_range, name .. "/grid_y", "int32")
  local grid_x = tf.add(graph, zeros, x_range, name .. "/grid_x", "int32")
  local grid = tf.stack(graph, { grid_y, grid_x }, 2, name .. "/grid",
    "int32")
  grid = tf.expand_dims(graph, grid, 0, name .. "/batched_grid", "int32")
  grid = tf.cast(graph, grid, "int32", flow_dtype,
    name .. "/grid_float")
  local query = tf.sub(graph, grid, tf.cast(graph, flow, flow_dtype,
    flow_dtype, name .. "/flow_cast"), name .. "/query", flow_dtype)
  local query_shape = pack_int32(graph, { batch, tf.mul(graph, height, width,
    name .. "/pixels", "int32"), 2 }, name .. "/query_shape")
  query = reshape_dynamic(graph, query, query_shape, name .. "/query_flat",
    flow_dtype)
  local queries = tf.unstack(graph, query, 2, 2, name .. "/queries",
    flow_dtype)
  local query_y, query_x = queries[1], queries[2]
  local max_y = tf.cast(graph, tf.sub(graph, height,
    tf.constant(graph, 2, name .. "/two_y", "int32"), name .. "/max_y_raw",
    "int32"), "int32", flow_dtype, name .. "/max_y")
  local max_x = tf.cast(graph, tf.sub(graph, width,
    tf.constant(graph, 2, name .. "/two_x", "int32"), name .. "/max_x_raw",
    "int32"), "int32", flow_dtype, name .. "/max_x")
  local zero_float = tf.constant(graph, 0, name .. "/zero_float", flow_dtype)
  local one_float = tf.constant(graph, 1, name .. "/one_float", flow_dtype)
  local floor_y = tf.maximum(graph, zero_float, tf.minimum(graph, query_y,
    max_y, name .. "/clamped_y", flow_dtype), name .. "/floor_y", flow_dtype)
  floor_y = floor_float(graph, floor_y, name .. "/floor_y_op", flow_dtype)
  local floor_x = tf.maximum(graph, zero_float, tf.minimum(graph, query_x,
    max_x, name .. "/clamped_x", flow_dtype), name .. "/floor_x", flow_dtype)
  floor_x = floor_float(graph, floor_x, name .. "/floor_x_op", flow_dtype)
  local int_y = tf.cast(graph, floor_y, flow_dtype, "int32", name .. "/int_y")
  local int_x = tf.cast(graph, floor_x, flow_dtype, "int32", name .. "/int_x")
  local ceil_y = tf.add(graph, int_y, tf.constant(graph, 1, name .. "/one_y",
    "int32"), name .. "/ceil_y", "int32")
  local ceil_x = tf.add(graph, int_x, tf.constant(graph, 1, name .. "/one_x",
    "int32"), name .. "/ceil_x", "int32")
  local alpha_y = tf.minimum(graph, tf.maximum(graph, tf.sub(graph, query_y,
    floor_y, name .. "/alpha_y_raw", flow_dtype), zero_float,
    name .. "/alpha_y_min", flow_dtype), one_float, name .. "/alpha_y",
    flow_dtype)
  local alpha_x = tf.minimum(graph, tf.maximum(graph, tf.sub(graph, query_x,
    floor_x, name .. "/alpha_x_raw", flow_dtype), zero_float,
    name .. "/alpha_x_min", flow_dtype), one_float, name .. "/alpha_x",
    flow_dtype)
  alpha_y = tf.expand_dims(graph, alpha_y, 2, name .. "/alpha_y_expanded",
    flow_dtype)
  alpha_x = tf.expand_dims(graph, alpha_x, 2, name .. "/alpha_x_expanded",
    flow_dtype)
  local grid_shape = pack_int32(graph, { tf.mul(graph, batch, tf.mul(graph,
    height, width, name .. "/pixel_count", "int32"), name .. "/grid_pixels",
    "int32"), channels }, name .. "/grid_shape")
  local flat_grid = reshape_dynamic(graph, image, grid_shape,
    name .. "/flat_grid", img_dtype)
  local batch_offsets = tf.mul(graph, range_int32(graph, batch,
    name .. "/batch_range"), tf.mul(graph, height, width,
    name .. "/image_pixels", "int32"), name .. "/batch_offsets_raw", "int32")
  batch_offsets = tf.reshape(graph, batch_offsets, { -1, 1 },
    name .. "/batch_offsets", "int32")
  local pixels = tf.mul(graph, height, width, name .. "/num_pixels", "int32")
  local function gather(y, x, label)
    local linear = tf.add(graph, batch_offsets, tf.add(graph, tf.mul(graph, y,
      width, name .. "/" .. label .. "_y_offset", "int32"), x,
      name .. "/" .. label .. "_offset", "int32"),
      name .. "/" .. label .. "_linear", "int32")
    local values = tf.gather(graph, flat_grid, linear, 0,
      name .. "/" .. label, img_dtype)
    local gathered_shape = pack_int32(graph, { batch, pixels, channels },
      name .. "/" .. label .. "_shape")
    return reshape_dynamic(graph, values, gathered_shape,
      name .. "/" .. label .. "_reshaped", img_dtype)
  end
  local top_left = gather(int_y, int_x, "top_left")
  local top_right = gather(int_y, ceil_x, "top_right")
  local bottom_left = gather(ceil_y, int_x, "bottom_left")
  local bottom_right = gather(ceil_y, ceil_x, "bottom_right")
  local top = tf.add(graph, top_left, tf.mul(graph, alpha_x, tf.sub(graph,
    top_right, top_left, name .. "/top_difference", img_dtype),
    name .. "/top_scaled", img_dtype), name .. "/top", img_dtype)
  local bottom = tf.add(graph, bottom_left, tf.mul(graph, alpha_x,
    tf.sub(graph, bottom_right, bottom_left, name .. "/bottom_difference",
      img_dtype), name .. "/bottom_scaled", img_dtype),
    name .. "/bottom", img_dtype)
  local interpolated = tf.add(graph, top, tf.mul(graph, alpha_y,
    tf.sub(graph, bottom, top, name .. "/vertical_difference", img_dtype),
    name .. "/vertical_scaled", img_dtype), name .. "/interpolated", img_dtype)
  local output_shape = pack_int32(graph, { batch, height, width, channels },
    name .. "/output_shape")
  return reshape_dynamic(graph, interpolated, output_shape, name, img_dtype)
end

Image.DenseImageWarp = Image.dense_image_warp

-- Convert translation vectors to flat projective transform rows, following
-- tfa.image.translations_to_projective_transforms.
function Image.translations_to_projective_transforms(graph, translations,
    options)
  options = options or {}
  local name = options.name or "translations_to_projective_transforms"
  if type(translations) ~= "table" or #translations == 0 then
    error(name .. " requires a translation pair or list of pairs", 3)
  end
  local pairs = translations
  if type(translations[1]) == "number" then pairs = { translations } end
  local rows = {}
  for index, pair in ipairs(pairs) do
    if type(pair) ~= "table" or #pair ~= 2 or
        type(pair[1]) ~= "number" or type(pair[2]) ~= "number" then
      error(name .. " translations must be [dx, dy] pairs", 3)
    end
    rows[index] = { 1, 0, -pair[1], 0, 1, -pair[2], 0, 0 }
  end
  return tf.constant(graph, rows, name, "float32")
end

Image.TranslationsToProjectiveTransforms =
  Image.translations_to_projective_transforms

-- Convert flat projective transforms to 3x3 matrices, following
-- tfa.image.flat_transforms_to_matrices.
function Image.flat_transforms_to_matrices(graph, transforms, options)
  options = options or {}
  local name = options.name or "flat_transforms_to_matrices"
  local rows = rows_tensor(graph, transforms, name)
  return flat_to_matrices(graph, rows, name)
end

Image.FlatTransformsToMatrices = Image.flat_transforms_to_matrices

-- Convert 3x3 projective matrices to flat transforms, following
-- tfa.image.matrices_to_flat_transforms.
function Image.matrices_to_flat_transforms(graph, matrices, options)
  options = options or {}
  local name = options.name or "matrices_to_flat_transforms"
  if type(matrices) ~= "table" or #matrices == 0 then
    error(name .. " requires a matrix or list of matrices", 3)
  end
  if type(matrices[1]) == "number" then matrices = { matrices } end
  local flat = tf.reshape(graph, tf.constant(graph, matrices,
    name .. "/matrix", "float32"), { -1, 9 }, name .. "/flat", "float32")
  local linear = tf.slice(graph, flat, { 0, 0 }, { -1, 8 },
    name .. "/linear", "float32")
  local scale = tf.slice(graph, flat, { 0, 8 }, { -1, 1 },
    name .. "/scale", "float32")
  return tf.div(graph, linear, scale, name, "float32")
end

Image.MatricesToFlatTransforms = Image.matrices_to_flat_transforms

-- Horizontal shear, following tfa.image.shear_x.  options.replace controls
-- constant fill and options.interpolation defaults to nearest.
function Image.shear_x(graph, image, level, options)
  options = options or {}
  local name = options.name or "shear_x"
  if type(level) ~= "number" or level ~= level or level == math.huge or
      level == -math.huge then
    error(name .. " level must be a finite number", 3)
  end
  return Image.transform(graph, image, { 1, level, 0, 0, 1, 0, 0, 0 },
    { name = name, interpolation = options.interpolation or "nearest",
      fill_mode = options.fill_mode or "constant",
      fill_value = options.replace or 0 })
end

Image.ShearX = Image.shear_x

-- Vertical shear, following tfa.image.shear_y.
function Image.shear_y(graph, image, level, options)
  options = options or {}
  local name = options.name or "shear_y"
  if type(level) ~= "number" or level ~= level or level == math.huge or
      level == -math.huge then
    error(name .. " level must be a finite number", 3)
  end
  return Image.transform(graph, image, { 1, 0, 0, level, 1, 0, 0, 0 },
    { name = name, interpolation = options.interpolation or "nearest",
      fill_mode = options.fill_mode or "constant",
      fill_value = options.replace or 0 })
end

Image.ShearY = Image.shear_y

local function random_positive(graph, maximum, name, seed, seed2)
  local desc = graph:new_operation("RandomUniform", name)
  desc:add_input(tf.constant(graph, {}, name .. "/shape", "int32"))
  desc:set_type("dtype", "float32")
  desc:set_int("seed", seed or 0)
  desc:set_int("seed2", seed2 or 0)
  local unit = desc:finish()
  return tf.mul(graph, unit, tf.cast(graph, maximum, "int32", "float32",
    name .. "/maximum"), name .. "/scaled", "float32")
end

function Image.random_brightness(graph, input, max_delta, options)
  options = options or {}
  local name = options.name or "random_brightness"
  local dtype = options.dtype or input.dtype or "float32"
  if type(max_delta) ~= "number" or max_delta ~= max_delta or max_delta < 0 or
      max_delta == math.huge then
    error(name .. " max_delta must be finite and non-negative", 3)
  end
  local delta = random_uniform_scalar(graph, -max_delta, max_delta,
    name .. "/delta", dtype, options.seed, options.seed2)
  return tf.add(graph, input, delta, name, dtype)
end

Image.RandomBrightness = Image.random_brightness

function Image.random_contrast(graph, input, lower, upper, options)
  options = options or {}
  local name = options.name or "random_contrast"
  if type(lower) ~= "number" or type(upper) ~= "number" or lower ~= lower or
      upper ~= upper or lower < 0 or upper < lower or upper == math.huge then
    error(name .. " requires finite bounds with 0 <= lower <= upper", 3)
  end
  local factor
  if lower == upper then
    factor = tf.constant(graph, lower, name .. "/factor", "float32")
  else
    factor = random_uniform_scalar(graph, lower, upper, name .. "/factor",
      "float32", options.seed, options.seed2)
  end
  return Image.adjust_contrast(graph, input, factor, name)
end

Image.RandomContrast = Image.random_contrast

function Image.random_saturation(graph, input, lower, upper, options)
  options = options or {}
  local name = options.name or "random_saturation"
  if type(lower) ~= "number" or type(upper) ~= "number" or lower ~= lower or
      upper ~= upper or lower < 0 or upper < lower or upper == math.huge then
    error(name .. " requires finite bounds with 0 <= lower <= upper", 3)
  end
  local factor
  if lower == upper then
    factor = tf.constant(graph, lower, name .. "/factor", "float32")
  else
    factor = random_uniform_scalar(graph, lower, upper, name .. "/factor",
      "float32", options.seed, options.seed2)
  end
  return Image.adjust_saturation(graph, input, factor, name)
end

Image.RandomSaturation = Image.random_saturation

function Image.random_hue(graph, input, max_delta, options)
  options = options or {}
  local name = options.name or "random_hue"
  if type(max_delta) ~= "number" or max_delta ~= max_delta or max_delta < 0 or
      max_delta == math.huge then
    error(name .. " max_delta must be finite and non-negative", 3)
  end
  local delta
  if max_delta == 0 then
    delta = tf.constant(graph, 0, name .. "/delta", "float32")
  else
    delta = random_uniform_scalar(graph, -max_delta, max_delta,
      name .. "/delta", "float32", options.seed, options.seed2)
  end
  return Image.adjust_hue(graph, input, delta, name .. "/adjust")
end

Image.RandomHue = Image.random_hue

local function slice_dynamic(graph, input, begin_values, size_values, name,
    dtype)
  local desc = graph:new_operation("Slice", name)
  desc:add_input(input)
  desc:add_input(pack_int32(graph, begin_values, name .. "/begin"))
  desc:add_input(pack_int32(graph, size_values, name .. "/size"))
  desc:set_type("T", dtype)
  desc:set_type("Index", "int32")
  return desc:finish()
end

function Image.random_crop(graph, input, size, options)
  options = options or {}
  local name = options.name or "random_crop"
  local dtype = options.dtype or input.dtype or "float32"
  if type(size) ~= "table" or #size ~= 2 then
    error(name .. " requires size = {height, width}", 3)
  end
  for _, value in ipairs(size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " crop dimensions must be positive integers", 3)
    end
  end
  local shape = tf.shape(graph, input, name .. "/shape", dtype)
  local function dimension(index, label)
    return tf.gather(graph, shape,
      tf.constant(graph, index, name .. "/" .. label .. "_index", "int32"), 0,
      name .. "/" .. label, "int32")
  end
  local batch = dimension(0, "batch")
  local height = dimension(1, "height")
  local width = dimension(2, "width")
  local channels = dimension(3, "channels")
  local one = tf.constant(graph, 1, name .. "/one", "int32")
  local max_top = tf.add(graph, tf.sub(graph, height,
    tf.constant(graph, size[1], name .. "/crop_height", "int32"),
    name .. "/top_range", "int32"), one, name .. "/top_max", "int32")
  local max_left = tf.add(graph, tf.sub(graph, width,
    tf.constant(graph, size[2], name .. "/crop_width", "int32"),
    name .. "/left_range", "int32"), one, name .. "/left_max", "int32")
  local top = tf.cast(graph, floor_float(graph, random_positive(graph,
    max_top, name .. "/top_random", options.seed, options.seed2),
    name .. "/top_floor", "float32"), "float32", "int32", name .. "/top")
  local left = tf.cast(graph, floor_float(graph, random_positive(graph,
    max_left, name .. "/left_random", options.seed, options.seed2),
    name .. "/left_floor", "float32"), "float32", "int32", name .. "/left")
  return slice_dynamic(graph, input, { 0, top, left, 0 },
    { batch, size[1], size[2], channels }, name, dtype)
end

Image.RandomCrop = Image.random_crop

function Image.resize_bicubic(graph, input, height, width, name, options)
  options = options or {}
  name = name or "resize_bicubic"
  local dtype = options.dtype or input.dtype or "float32"
  validate_resize_dimensions(height, width, name)
  local desc = graph:new_operation("ResizeBicubic", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, { height, width }, name .. "/size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_bool("align_corners", options.align_corners == true)
  desc:set_bool("half_pixel_centers", options.half_pixel_centers ~= false)
  return desc:finish()
end

Image.ResizeBicubic = Image.resize_bicubic

function Image.crop_and_resize(graph, image, boxes, box_ind, crop_size, options)
  options = options or {}
  local name = options.name or "crop_and_resize"
  local dtype = options.dtype or image.dtype or "float32"
  if type(crop_size) ~= "table" or #crop_size ~= 2 then
    error(name .. " requires crop_size = {height, width}", 3)
  end
  for _, value in ipairs(crop_size) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 1 then
      error(name .. " crop dimensions must be positive integers", 3)
    end
  end
  local boxes_op = type(boxes) == "table" and
    tf.constant(graph, boxes, name .. "/boxes", "float32") or boxes
  local indices_op = type(box_ind) == "table" and
    tf.constant(graph, box_ind, name .. "/box_ind", "int32") or box_ind
  local method = string.lower(options.method or "bilinear")
  if method ~= "bilinear" and method ~= "nearest" then
    error(name .. " method must be 'bilinear' or 'nearest'", 3)
  end
  local desc = graph:new_operation("CropAndResize", name)
  desc:add_input(image)
  desc:add_input(boxes_op)
  desc:add_input(indices_op)
  desc:add_input(tf.constant(graph, crop_size, name .. "/crop_size",
    "int32"))
  desc:set_type("T", dtype)
  desc:set_float("extrapolation_value", options.extrapolation_value or 0)
  desc:set_string("method", method)
  return desc:finish()
end

Image.CropAndResize = Image.crop_and_resize

local function static_image_shape(name, options, input)
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires options.input_shape with rank 4", 3)
  end
  for _, value in ipairs(shape) do
    if type(value) ~= "number" or value < 1 then
      error(name .. " requires static positive input dimensions", 3)
    end
  end
  return shape
end

function Image.pad_to_bounding_box(graph, input, offset_height, offset_width,
    target_height, target_width, options)
  options = options or {}
  local name = options.name or "pad_to_bounding_box"
  local shape = static_image_shape(name, options, input)
  local height, width = shape[2], shape[3]
  if offset_height < 0 or offset_width < 0 or target_height <
      offset_height + height or target_width < offset_width + width then
    error(name .. " target box must contain the image at the requested offset",
      3)
  end
  local paddings = {
    { 0, 0 },
    { offset_height, target_height - height - offset_height },
    { offset_width, target_width - width - offset_width },
    { 0, 0 },
  }
  local dtype = options.dtype or input.dtype or "float32"
  return tf.pad(graph, input, paddings, "CONSTANT", name, dtype)
end

Image.PadToBoundingBox = Image.pad_to_bounding_box

function Image.crop_to_bounding_box(graph, input, offset_height, offset_width,
    target_height, target_width, options)
  options = options or {}
  local name = options.name or "crop_to_bounding_box"
  local shape = static_image_shape(name, options, input)
  if offset_height < 0 or offset_width < 0 or target_height < 1 or
      target_width < 1 or offset_height + target_height > shape[2] or
      offset_width + target_width > shape[3] then
    error(name .. " crop box is outside the input image", 3)
  end
  local dtype = options.dtype or input.dtype or "float32"
  return tf.slice(graph, input, { 0, offset_height, offset_width, 0 },
    { shape[1], target_height, target_width, shape[4] }, name, dtype)
end

Image.CropToBoundingBox = Image.crop_to_bounding_box

function Image.resize_with_pad(graph, input, target_height, target_width,
    options)
  options = options or {}
  local name = options.name or "resize_with_pad"
  local shape = static_image_shape(name, options, input)
  if target_height < 1 or target_width < 1 then
    error(name .. " target dimensions must be positive", 3)
  end
  local scale = math.min(target_height / shape[2], target_width / shape[3])
  local new_height = math.max(1, math.floor(shape[2] * scale))
  local new_width = math.max(1, math.floor(shape[3] * scale))
  local resized = Image.bilinear_resize(graph, input, new_height, new_width,
    name .. "/resize", { dtype = options.dtype })
  local offset_height = math.floor((target_height - new_height) / 2)
  local offset_width = math.floor((target_width - new_width) / 2)
  return Image.pad_to_bounding_box(graph, resized, offset_height, offset_width,
    target_height, target_width, { name = name, dtype = options.dtype,
      input_shape = { shape[1], new_height, new_width, shape[4] } })
end

Image.ResizeWithPad = Image.resize_with_pad

function Image.central_crop(graph, input, fraction, options)
  options = options or {}
  local name = options.name or "central_crop"
  local shape = static_image_shape(name, options, input)
  if type(fraction) ~= "number" or fraction ~= fraction or fraction <= 0 or
      fraction > 1 then
    error(name .. " fraction must be in (0, 1]", 3)
  end
  local target_height = math.max(1, math.floor(shape[2] * fraction))
  local target_width = math.max(1, math.floor(shape[3] * fraction))
  local offset_height = math.floor((shape[2] - target_height) / 2)
  local offset_width = math.floor((shape[3] - target_width) / 2)
  return Image.crop_to_bounding_box(graph, input, offset_height, offset_width,
    target_height, target_width, { name = name, input_shape = shape })
end

Image.CentralCrop = Image.central_crop

local function color_matrix(graph, input, values, name, dtype)
  local rank = (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 images", 3)
  end
  local flat = tf.reshape(graph, input, { -1, 3 }, name .. "/flat", dtype)
  local transformed = tf.matmul(graph, flat, tf.constant(graph, values,
    name .. "/matrix", dtype), name .. "/transformed", dtype)
  local shape = tf.shape(graph, input, name .. "/shape", dtype)
  return reshape_dynamic(graph, transformed, shape, name, dtype)
end

function Image.rgb_to_yuv(graph, input, name)
  name = name or "rgb_to_yuv"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 0.299, -0.14713, 0.615 },
    { 0.587, -0.28886, -0.51499 },
    { 0.114, 0.436, -0.10001 },
  }, name, dtype)
end

Image.RGBToYUV = Image.rgb_to_yuv

function Image.yuv_to_rgb(graph, input, name)
  name = name or "yuv_to_rgb"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 1, 1, 1 },
    { 0, -0.39465, 2.03211 },
    { 1.13983, -0.58060, 0 },
  }, name, dtype)
end

Image.YUVToRGB = Image.yuv_to_rgb

function Image.rgb_to_yiq(graph, input, name)
  name = name or "rgb_to_yiq"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 0.299, 0.587, 0.114 },
    { 0.596, -0.274, -0.322 },
    { 0.211, -0.523, 0.312 },
  }, name, dtype)
end

Image.RGBToYIQ = Image.rgb_to_yiq

function Image.yiq_to_rgb(graph, input, name)
  name = name or "yiq_to_rgb"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 1, 0.95617069, 0.62143257 },
    { 1, -0.2726886, -0.64681324 },
    { 1, -1.103744, 1.70062309 },
  }, name, dtype)
end

Image.YIQToRGB = Image.yiq_to_rgb

local function floor_div_int(graph, a, b, name)
  local desc = graph:new_operation("FloorDiv", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", "int32")
  return desc:finish()
end

local function equalize_channel(graph, channel, bins, name, dtype)
  local values = tf.cast(graph, channel, channel.dtype or dtype, "int32",
    name .. "/values")
  local flat = tf.reshape(graph, values, { -1 }, name .. "/flat", "int32")
  local range = tf.constant(graph, { 0, bins - 1 }, name .. "/range", "int32")
  local histogram_desc = graph:new_operation("HistogramFixedWidth",
    name .. "/histogram")
  histogram_desc:add_input(flat)
  histogram_desc:add_input(range)
  histogram_desc:add_input(tf.constant(graph, bins, name .. "/nbins",
    "int32"))
  histogram_desc:set_type("T", "int32")
  histogram_desc:set_type("dtype", "int32")
  local histogram = histogram_desc:finish()
  local nonzero = tf.boolean_mask(graph, histogram, tf.not_equal(graph,
    histogram, tf.constant(graph, 0, name .. "/zero", "int32"),
    name .. "/nonzero_mask", "int32"), name .. "/nonzero", "int32")
  local nonzero_shape = tf.shape(graph, nonzero,
    name .. "/nonzero_shape", "int32")
  local count = tf.gather(graph, nonzero_shape,
    tf.constant(graph, 0, name .. "/nonzero_dimension", "int32"), 0,
    name .. "/nonzero_count", "int32")
  local last = tf.gather(graph, nonzero, tf.sub(graph, count,
    tf.constant(graph, 1, name .. "/one", "int32"), name .. "/last_index",
    "int32"), 0, name .. "/last", "int32")
  local total = tf.reduce_sum(graph, nonzero, { 0 }, name .. "/total",
    "int32", false)
  local step = floor_div_int(graph, tf.sub(graph, total, last,
    name .. "/step_numerator", "int32"), tf.constant(graph, bins - 1,
    name .. "/bins_minus_one", "int32"), name .. "/step")
  local safe_step = tf.maximum(graph, step, tf.constant(graph, 1,
    name .. "/step_one", "int32"), name .. "/safe_step", "int32")
  local cumsum = tf.cumsum(graph, histogram, 0, name .. "/cumsum", "int32",
    true, false)
  local half_step = floor_div_int(graph, safe_step, tf.constant(graph, 2,
    name .. "/two", "int32"), name .. "/half_step")
  local lut = floor_div_int(graph, tf.add(graph, cumsum, half_step,
    name .. "/lut_numerator", "int32"), safe_step, name .. "/lut")
  lut = tf.clip_by_value(graph, lut, 0, bins - 1, name .. "/lut_clipped",
    "int32")
  local equalized = tf.gather(graph, lut, values, 0, name .. "/equalized",
    "int32")
  equalized = tf.where(graph, tf.equal(graph, step, tf.constant(graph, 0,
    name .. "/step_zero", "int32"), name .. "/step_is_zero", "int32"), values,
    equalized, name .. "/selected", "int32")
  return tf.cast(graph, equalized, "int32", channel.dtype or dtype, name)
end

-- Histogram equalization for rank-3 HWC or rank-4 NHWC static images.
function Image.equalize(graph, input, options)
  options = options or {}
  local name = options.name or "equalize"
  local dtype = options.dtype or input.dtype or "float32"
  local bins = options.bins or 256
  if type(bins) ~= "number" or bins % 1 ~= 0 or bins < 2 then
    error(name .. " bins must be an integer >= 2", 3)
  end
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or (#shape ~= 3 and #shape ~= 4) then
    error(name .. " requires a static rank-3 or rank-4 input shape", 3)
  end
  local rank = #shape
  local image = input
  if rank == 3 then
    image = tf.expand_dims(graph, input, 0, name .. "/batch", dtype)
    shape = { 1, shape[1], shape[2], shape[3] }
  end
  local batch, height, width, channels = shape[1], shape[2], shape[3],
    shape[4]
  local batches = {}
  for batch_index = 1, batch do
    local channel_outputs = {}
    for channel_index = 1, channels do
      local channel = tf.slice(graph, image,
        { batch_index - 1, 0, 0, channel_index - 1 }, { 1, height, width, 1 },
        name .. "/slice_" .. batch_index .. "_" .. channel_index, dtype)
      channel = tf.squeeze(graph, channel, { 0, 3 },
        name .. "/channel_" .. batch_index .. "_" .. channel_index, dtype)
      channel_outputs[channel_index] = equalize_channel(graph, channel, bins,
        name .. "/equalize_" .. batch_index .. "_" .. channel_index, dtype)
    end
    batches[batch_index] = tf.stack(graph, channel_outputs, 2,
      name .. "/batch_image_" .. batch_index, dtype)
  end
  local output = tf.stack(graph, batches, 0, name .. "/output", dtype)
  if rank == 3 then
    output = tf.squeeze(graph, output, 0, name .. "/unbatch", dtype)
  end
  return output
end

Image.Equalize = Image.equalize

local function pack_float(graph, values, name, dtype)
  local inputs = {}
  for index, value in ipairs(values) do
    if type(value) == "number" then
      inputs[index] = tf.constant(graph, value, name .. "/" .. index, dtype)
    else
      inputs[index] = value
    end
  end
  local desc = graph:new_operation("Pack", name)
  desc:add_inputs(inputs)
  desc:set_type("T", dtype)
  desc:set_int("axis", 0)
  desc:set_int("N", #inputs)
  return desc:finish()
end

local function transform_row(graph, values, name, dtype, image, options)
  local row = pack_float(graph, values, name .. "/row", dtype)
  row = tf.reshape(graph, row, { 1, 8 }, name .. "/matrix", dtype)
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(image.shape) == "table" and #image.shape) or 4
  local image_4d = to_4d_image(graph, image, rank, name .. "/image", dtype)
  local interpolation = string.upper(options.interpolation or "nearest")
  local fill_mode = string.upper(options.fill_mode or "constant")
  validate_transform_mode(interpolation, fill_mode, name)
  local output = apply_projective_transform(graph, image_4d, row, interpolation,
    fill_mode, options.fill_value or 0, options.output_shape, name, dtype)
  return from_4d_image(graph, output, rank, name, dtype)
end

local function random_static_shape(input, options, name)
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or (#shape ~= 3 and #shape ~= 4) then
    error(name .. " requires a static rank-3 or rank-4 input shape", 3)
  end
  for _, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension < 1 then
      error(name .. " requires static positive dimensions", 3)
    end
  end
  return shape
end

function Image.random_flip_left_right(graph, input, options)
  options = options or {}
  local name = options.name or "random_flip_left_right"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local coin = random_uniform_scalar(graph, 0, 1, name .. "/coin", dtype,
    options.seed, options.seed2)
  local pick = tf.less(graph, coin, tf.constant(graph, 0.5, name .. "/half",
    dtype), name .. "/pick", dtype)
  local flipped = Image.flip_left_right(graph, input, name .. "/flipped")
  return tf.where(graph, pick, flipped, input, name .. "/output", dtype)
end

Image.RandomFlipLeftRight = Image.random_flip_left_right

function Image.random_flip_up_down(graph, input, options)
  options = options or {}
  local name = options.name or "random_flip_up_down"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local coin = random_uniform_scalar(graph, 0, 1, name .. "/coin", dtype,
    options.seed, options.seed2)
  local pick = tf.less(graph, coin, tf.constant(graph, 0.5, name .. "/half",
    dtype), name .. "/pick", dtype)
  local flipped = Image.flip_up_down(graph, input, name .. "/flipped")
  return tf.where(graph, pick, flipped, input, name .. "/output", dtype)
end

Image.RandomFlipUpDown = Image.random_flip_up_down

function Image.random_rotate(graph, input, options)
  options = options or {}
  local name = options.name or "random_rotate"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = random_static_shape(input, options, name)
  local minimum = options.min_angle or -math.pi / 4
  local maximum = options.max_angle or math.pi / 4
  if minimum > maximum then
    error(name .. " min_angle must not exceed max_angle", 3)
  end
  local angle = random_uniform_scalar(graph, minimum, maximum,
    name .. "/angle", dtype, options.seed, options.seed2)
  local cosine = trig(graph, "Cos", angle, name .. "/cos", dtype)
  local sine = trig(graph, "Sin", angle, name .. "/sin", dtype)
  local negative_sine = tf.mul(graph, sine, tf.constant(graph, -1,
    name .. "/negative_one", dtype), name .. "/negative_sine", dtype)
  local height = shape[#shape == 4 and 2 or 1]
  local width = shape[#shape == 4 and 3 or 2]
  local h_minus_one = tf.constant(graph, height - 1,
    name .. "/height_minus_one", dtype)
  local w_minus_one = tf.constant(graph, width - 1,
    name .. "/width_minus_one", dtype)
  local two = tf.constant(graph, 2, name .. "/two", dtype)
  local x_offset = tf.div(graph, tf.sub(graph, w_minus_one, tf.sub(graph,
    tf.mul(graph, cosine, w_minus_one, name .. "/cos_width", dtype),
    tf.mul(graph, sine, h_minus_one, name .. "/sin_height", dtype),
    name .. "/x_inner", dtype), name .. "/x_difference", dtype), two,
    name .. "/x_offset", dtype)
  local y_offset = tf.div(graph, tf.sub(graph, h_minus_one, tf.add(graph,
    tf.mul(graph, sine, w_minus_one, name .. "/sin_width", dtype),
    tf.mul(graph, cosine, h_minus_one, name .. "/cos_height", dtype),
    name .. "/y_inner", dtype), name .. "/y_difference", dtype), two,
    name .. "/y_offset", dtype)
  return transform_row(graph, { cosine, negative_sine, x_offset, sine, cosine,
    y_offset, 0, 0 }, name, dtype, input, options)
end

Image.RandomRotate = Image.random_rotate

function Image.random_translate(graph, input, options)
  options = options or {}
  local name = options.name or "random_translate"
  local dtype = options.dtype or input.dtype or "float32"
  random_static_shape(input, options, name)
  local max_dx = options.max_dx or 0
  local max_dy = options.max_dy or 0
  if max_dx < 0 or max_dy < 0 then
    error(name .. " translations must be non-negative", 3)
  end
  local dx = random_uniform_scalar(graph, -max_dx, max_dx, name .. "/dx",
    dtype, options.seed, options.seed2)
  local dy = random_uniform_scalar(graph, -max_dy, max_dy, name .. "/dy",
    dtype, options.seed, options.seed2)
  dx = tf.mul(graph, dx, tf.constant(graph, -1, name .. "/negative_one",
    dtype), name .. "/negative_dx", dtype)
  dy = tf.mul(graph, dy, tf.constant(graph, -1, name .. "/negative_one_y",
    dtype), name .. "/negative_dy", dtype)
  return transform_row(graph, { 1, 0, dx, 0, 1, dy, 0, 0 }, name, dtype,
    input, options)
end

Image.RandomTranslate = Image.random_translate

function Image.random_shear(graph, input, options)
  options = options or {}
  local name = options.name or "random_shear"
  local dtype = options.dtype or input.dtype or "float32"
  random_static_shape(input, options, name)
  local maximum = options.max_shear or 0
  if maximum < 0 then
    error(name .. " max_shear must be non-negative", 3)
  end
  local level = random_uniform_scalar(graph, -maximum, maximum,
    name .. "/level", dtype, options.seed, options.seed2)
  local axis = options.axis or "x"
  local values
  if axis == "x" then
    values = { 1, 0, 0, level, 1, 0, 0, 0 }
  elseif axis == "y" then
    values = { 1, level, 0, 0, 1, 0, 0, 0 }
  else
    error(name .. " axis must be 'x' or 'y'", 3)
  end
  return transform_row(graph, values, name, dtype, input, options)
end

Image.RandomShear = Image.random_shear

local function random_probability(options, name)
  local probability = options.probability
  if probability == nil then probability = 0.5 end
  if type(probability) ~= "number" or probability < 0 or probability > 1 then
    error(name .. " probability must be in [0, 1]", 3)
  end
  return probability
end

local function probability_pick(graph, probability, name, dtype, seed, seed2)
  if probability == 0 then
    return tf.constant(graph, false, name .. "/never", "bool")
  elseif probability == 1 then
    return tf.constant(graph, true, name .. "/always", "bool")
  end
  local coin = random_uniform_scalar(graph, 0, 1, name .. "/coin", dtype,
    seed, seed2)
  return tf.less(graph, coin, tf.constant(graph, probability,
    name .. "/probability", dtype), name .. "/pick", dtype)
end

function Image.random_gamma(graph, input, options)
  options = options or {}
  local name = options.name or "random_gamma"
  local dtype = options.dtype or input.dtype or "float32"
  local minimum = options.min_gamma or 0.8
  local maximum = options.max_gamma or 1.2
  local gain = options.gain or 1
  if minimum <= 0 or maximum < minimum then
    error(name .. " gamma range must satisfy 0 < min_gamma <= max_gamma", 3)
  end
  if options.training == false then return input end
  local gamma = random_uniform_scalar(graph, minimum, maximum,
    name .. "/gamma", dtype, options.seed, options.seed2)
  local powered = pow_op(graph, input, gamma, name .. "/power", dtype)
  return tf.mul(graph, powered, tf.constant(graph, gain, name .. "/gain",
    dtype), name .. "/output", dtype)
end

Image.RandomGamma = Image.random_gamma

function Image.random_invert(graph, input, options)
  options = options or {}
  local name = options.name or "random_invert"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local probability = random_probability(options, name)
  local pick = probability_pick(graph, probability, name, dtype,
    options.seed, options.seed2)
  local inverted = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    input, name .. "/inverted", dtype)
  return tf.where(graph, pick, inverted, input, name .. "/output", dtype)
end

Image.RandomInvert = Image.random_invert

function Image.random_solarize(graph, input, options)
  options = options or {}
  local name = options.name or "random_solarize"
  local dtype = options.dtype or input.dtype or "float32"
  local threshold = options.threshold or 0.5
  if type(threshold) ~= "number" or threshold < 0 or threshold > 1 then
    error(name .. " threshold must be in [0, 1]", 3)
  end
  local inverted = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    input, name .. "/inverted", dtype)
  local mask = tf.greater(graph, input, tf.constant(graph, threshold,
    name .. "/threshold", dtype), name .. "/mask", dtype)
  return tf.where(graph, mask, inverted, input, name .. "/output", dtype)
end

Image.RandomSolarize = Image.random_solarize

function Image.random_posterize(graph, input, options)
  options = options or {}
  local name = options.name or "random_posterize"
  local dtype = options.dtype or input.dtype or "float32"
  local bits = options.bits or 4
  if type(bits) ~= "number" or bits % 1 ~= 0 or bits < 1 or bits > 8 then
    error(name .. " bits must be an integer in [1, 8]", 3)
  end
  local levels = tf.constant(graph, 2 ^ bits, name .. "/levels", dtype)
  local scaled = tf.mul(graph, input, levels, name .. "/scaled", dtype)
  local floored = tf.floor(graph, scaled, name .. "/floored", dtype)
  return tf.div(graph, floored, levels, name .. "/output", dtype)
end

Image.RandomPosterize = Image.random_posterize

function Image.random_equalize(graph, input, options)
  options = options or {}
  local name = options.name or "random_equalize"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local probability = random_probability(options, name)
  local pick = probability_pick(graph, probability, name, dtype,
    options.seed, options.seed2)
  local equalized = Image.equalize(graph, input, { bins = options.bins,
    input_shape = options.input_shape, name = name .. "/equalize",
    dtype = dtype })
  return tf.where(graph, pick, equalized, input, name .. "/output", dtype)
end

Image.RandomEqualize = Image.random_equalize

local function convolution_filter(graph, input, kernel, name, options)
  options = options or {}
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a static rank-4 NHWC input shape", 3)
  end
  local channels = shape[4]
  local filter_values = {}
  for row = 1, #kernel do
    filter_values[row] = {}
    for column = 1, #kernel[row] do
      filter_values[row][column] = {}
      for channel = 1, channels do
        filter_values[row][column][channel] = { kernel[row][column] }
      end
    end
  end
  local desc = graph:new_operation("DepthwiseConv2dNative", name)
  desc:add_input(input)
  desc:add_input(tf.constant(graph, filter_values, name .. "/kernel", dtype))
  desc:set_type("T", dtype)
  desc:set_int_list("strides", { 1, 1, 1, 1 })
  desc:set_string("padding", "VALID")
  desc:set_string("data_format", "NHWC")
  desc:set_int_list("dilations", { 1, 1, 1, 1 })
  return desc:finish()
end

function Image.box_blur(graph, input, options)
  options = options or {}
  local name = options.name or "box_blur"
  local kernel = {
    { 1 / 9, 1 / 9, 1 / 9 },
    { 1 / 9, 1 / 9, 1 / 9 },
    { 1 / 9, 1 / 9, 1 / 9 },
  }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.BoxBlur = Image.box_blur

function Image.sharpen(graph, input, options)
  options = options or {}
  local name = options.name or "sharpen"
  local kernel = {
    { 0, -1, 0 },
    { -1, 5, -1 },
    { 0, -1, 0 },
  }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.Sharpen = Image.sharpen

function Image.emboss(graph, input, options)
  options = options or {}
  local name = options.name or "emboss"
  local kernel = {
    { -2, -1, 0 },
    { -1, 1, 1 },
    { 0, 1, 2 },
  }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.Emboss = Image.emboss

function Image.edge_detect(graph, input, options)
  options = options or {}
  local name = options.name or "edge_detect"
  local kernel = {
    { 0, 1, 0 },
    { 1, -4, 1 },
    { 0, 1, 0 },
  }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.EdgeDetect = Image.edge_detect

function Image.motion_blur(graph, input, options)
  options = options or {}
  local name = options.name or "motion_blur"
  local kernel = { { 0.2, 0.2, 0.2, 0.2, 0.2 } }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.MotionBlur = Image.motion_blur

local function morphology_pool(graph, input, size, name, dtype)
  if type(size) ~= "number" or size % 1 ~= 0 or size < 1 then
    error(name .. " size must be a positive integer", 3)
  end
  local desc = graph:new_operation("MaxPool", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  desc:set_int_list("ksize", { 1, size, size, 1 })
  desc:set_int_list("strides", { 1, 1, 1, 1 })
  desc:set_string("padding", "SAME")
  desc:set_string("data_format", "NHWC")
  return desc:finish()
end

function Image.dilate2d(graph, input, size, options)
  options = options or {}
  local name = options.name or "dilate2d"
  local dtype = options.dtype or input.dtype or "float32"
  return morphology_pool(graph, input, size, name, dtype)
end

Image.Dilate2D = Image.dilate2d

function Image.erode2d(graph, input, size, options)
  options = options or {}
  local name = options.name or "erode2d"
  local dtype = options.dtype or input.dtype or "float32"
  local negative = tf.mul(graph, input, tf.constant(graph, -1,
    name .. "/negative_one", dtype), name .. "/negative", dtype)
  local pooled = morphology_pool(graph, negative, size, name .. "/pool",
    dtype)
  return tf.mul(graph, pooled, tf.constant(graph, -1, name .. "/negative_one_y",
    dtype), name .. "/output", dtype)
end

Image.Erode2D = Image.erode2d

function Image.morphological_gradient(graph, input, size, options)
  options = options or {}
  local name = options.name or "morphological_gradient"
  local dtype = options.dtype or input.dtype or "float32"
  local dilated = Image.dilate2d(graph, input, size, { name = name .. "/dilate",
    dtype = dtype })
  local eroded = Image.erode2d(graph, input, size, { name = name .. "/erode",
    dtype = dtype })
  return tf.sub(graph, dilated, eroded, name .. "/output", dtype)
end

Image.MorphologicalGradient = Image.morphological_gradient

function Image.threshold(graph, input, options)
  options = options or {}
  local name = options.name or "threshold"
  local dtype = options.dtype or input.dtype or "float32"
  local value = options.threshold or 0.5
  if type(value) ~= "number" or value ~= value or value == math.huge or
      value == -math.huge then
    error(name .. " threshold must be finite", 3)
  end
  local mask = tf.greater(graph, input, tf.constant(graph, value,
    name .. "/threshold", dtype), name .. "/mask", dtype)
  return tf.cast(graph, mask, "bool", dtype, name .. "/output")
end

Image.Threshold = Image.threshold

function Image.invert(graph, input, options)
  options = options or {}
  local name = options.name or "invert"
  local dtype = options.dtype or input.dtype or "float32"
  return tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype), input,
    name .. "/output", dtype)
end

Image.Invert = Image.invert

local function spatial_rank(input, options, name)
  local rank = options.rank or
    (type(options.input_shape) == "table" and #options.input_shape) or
    (type(input.shape) == "table" and #input.shape) or 4
  if rank ~= 3 and rank ~= 4 then
    error(name .. " supports rank-3 or rank-4 images", 3)
  end
  return rank
end

function Image.transpose_image(graph, input, options)
  options = options or {}
  local name = options.name or "transpose_image"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = spatial_rank(input, options, name)
  local permutation = rank == 4 and { 0, 2, 1, 3 } or { 1, 0, 2 }
  return tf.transpose(graph, input, permutation, name, dtype)
end

Image.TransposeImage = Image.transpose_image

function Image.rotate90(graph, input, options)
  options = options or {}
  local name = options.name or "rotate90"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = spatial_rank(input, options, name)
  local height_axis = rank == 4 and 1 or 0
  local transposed = Image.transpose_image(graph, input, { rank = rank,
    name = name .. "/transpose", dtype = dtype })
  return tf.reverse(graph, transposed, { height_axis }, name, dtype)
end

Image.Rotate90 = Image.rotate90

function Image.rotate180(graph, input, options)
  options = options or {}
  local name = options.name or "rotate180"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = spatial_rank(input, options, name)
  local axes = rank == 4 and { 1, 2 } or { 0, 1 }
  return tf.reverse(graph, input, axes, name, dtype)
end

Image.Rotate180 = Image.rotate180

function Image.rotate270(graph, input, options)
  options = options or {}
  local name = options.name or "rotate270"
  local dtype = options.dtype or input.dtype or "float32"
  local rank = spatial_rank(input, options, name)
  local width_axis = rank == 4 and 2 or 1
  local transposed = Image.transpose_image(graph, input, { rank = rank,
    name = name .. "/transpose", dtype = dtype })
  return tf.reverse(graph, transposed, { width_axis }, name, dtype)
end

Image.Rotate270 = Image.rotate270

function Image.random_rotate90(graph, input, options)
  options = options or {}
  local name = options.name or "random_rotate90"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local turns = options.k
  if turns ~= nil then
    if type(turns) ~= "number" or turns % 1 ~= 0 or turns < 0 or turns > 3 then
      error(name .. " k must be an integer in [0, 3]", 3)
    end
    if turns == 0 then return input end
    if turns == 1 then return Image.rotate90(graph, input, { name = name,
      dtype = dtype }) end
    if turns == 2 then return Image.rotate180(graph, input, { name = name,
      dtype = dtype }) end
    return Image.rotate270(graph, input, { name = name, dtype = dtype })
  end
  local quarter = Image.rotate90(graph, input, { name = name .. "/k1",
    dtype = dtype })
  local half = Image.rotate180(graph, input, { name = name .. "/k2",
    dtype = dtype })
  local three_quarters = Image.rotate270(graph, input, { name = name .. "/k3",
    dtype = dtype })
  local coin = random_uniform_scalar(graph, 0, 1, name .. "/coin", dtype,
    options.seed, options.seed2)
  local output = input
  output = tf.where(graph, tf.less(graph, coin, tf.constant(graph, 0.75,
    name .. "/three_quarters", dtype), name .. "/pick3", dtype),
    three_quarters, output, name .. "/select3", dtype)
  output = tf.where(graph, tf.less(graph, coin, tf.constant(graph, 0.5,
    name .. "/half", dtype), name .. "/pick2", dtype), half, output,
    name .. "/select2", dtype)
  output = tf.where(graph, tf.less(graph, coin, tf.constant(graph, 0.25,
    name .. "/quarter", dtype), name .. "/pick1", dtype), quarter, output,
    name .. "/select1", dtype)
  return output
end

Image.RandomRotate90 = Image.random_rotate90

function Image.rgb_to_ycbcr(graph, input, name)
  name = name or "rgb_to_ycbcr"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 0.299, -0.168736, 0.5 },
    { 0.587, -0.331264, -0.418688 },
    { 0.114, 0.5, -0.081312 },
  }, name, dtype)
end

Image.RGBToYCbCr = Image.rgb_to_ycbcr

function Image.ycbcr_to_rgb(graph, input, name)
  name = name or "ycbcr_to_rgb"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 1, 1, 1 },
    { 0, -0.344136, 1.772 },
    { 1.402, -0.714136, 0 },
  }, name, dtype)
end

Image.YCbCrToRGB = Image.ycbcr_to_rgb

function Image.rgb_to_ypbpr(graph, input, name)
  name = name or "rgb_to_ypbpr"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 0.299, -0.168736, 0.5 },
    { 0.587, -0.331264, -0.418688 },
    { 0.114, 0.5, -0.081312 },
  }, name, dtype)
end

Image.RGBToYPbPr = Image.rgb_to_ypbpr

function Image.rgb_to_xyz(graph, input, name)
  name = name or "rgb_to_xyz"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 0.4124564, 0.2126729, 0.0193339 },
    { 0.3575761, 0.7151522, 0.1191920 },
    { 0.1804375, 0.0721750, 0.9503041 },
  }, name, dtype)
end

Image.RGBToXYZ = Image.rgb_to_xyz

function Image.xyz_to_rgb(graph, input, name)
  name = name or "xyz_to_rgb"
  local dtype = input.dtype or "float32"
  return color_matrix(graph, input, {
    { 3.2404542, -0.9692660, 0.0556434 },
    { -1.5371385, 1.8760108, -0.2040259 },
    { -0.4985314, 0.0415560, 1.0572252 },
  }, name, dtype)
end

Image.XYZToRGB = Image.xyz_to_rgb

local function noise_shape(input, options, name)
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape == 0 then
    error(name .. " requires a static input shape", 3)
  end
  for _, dimension in ipairs(shape) do
    if type(dimension) ~= "number" or dimension < 1 then
      error(name .. " requires static positive dimensions", 3)
    end
  end
  return shape
end

function Image.add_gaussian_noise(graph, input, stddev, options)
  options = options or {}
  local name = options.name or "add_gaussian_noise"
  local dtype = options.dtype or input.dtype or "float32"
  stddev = stddev or 0.1
  if type(stddev) ~= "number" or stddev < 0 or stddev == math.huge then
    error(name .. " stddev must be finite and non-negative", 3)
  end
  if options.training == false or stddev == 0 then return input end
  local shape = noise_shape(input, options, name)
  local noise = tf.random_normal(graph, shape, name .. "/noise", dtype,
    options.seed)
  noise = tf.mul(graph, noise, tf.constant(graph, stddev, name .. "/stddev",
    dtype), name .. "/scaled_noise", dtype)
  return tf.add(graph, input, noise, name .. "/output", dtype)
end

Image.AddGaussianNoise = Image.add_gaussian_noise

function Image.salt_and_pepper_noise(graph, input, amount, options)
  options = options or {}
  local name = options.name or "salt_and_pepper_noise"
  local dtype = options.dtype or input.dtype or "float32"
  amount = amount or 0.05
  if type(amount) ~= "number" or amount < 0 or amount > 1 then
    error(name .. " amount must be in [0, 1]", 3)
  end
  if options.training == false or amount == 0 then return input end
  local shape = noise_shape(input, options, name)
  local noise = tf.random_uniform(graph, shape, name .. "/noise", dtype,
    options.seed)
  local salt_threshold = 1 - amount / 2
  local pepper_threshold = amount / 2
  local salt = tf.greater(graph, noise, tf.constant(graph, salt_threshold,
    name .. "/salt_threshold", dtype), name .. "/salt", dtype)
  local pepper = tf.less(graph, noise, tf.constant(graph, pepper_threshold,
    name .. "/pepper_threshold", dtype), name .. "/pepper", dtype)
  local output = tf.where(graph, salt, tf.constant(graph, 1, name .. "/one",
    dtype), input, name .. "/salted", dtype)
  return tf.where(graph, pepper, tf.constant(graph, 0, name .. "/zero", dtype),
    output, name .. "/output", dtype)
end

Image.SaltAndPepperNoise = Image.salt_and_pepper_noise

function Image.speckle_noise(graph, input, stddev, options)
  options = options or {}
  local name = options.name or "speckle_noise"
  local dtype = options.dtype or input.dtype or "float32"
  stddev = stddev or 0.1
  if type(stddev) ~= "number" or stddev < 0 or stddev == math.huge then
    error(name .. " stddev must be finite and non-negative", 3)
  end
  if options.training == false or stddev == 0 then return input end
  local shape = noise_shape(input, options, name)
  local noise = tf.random_normal(graph, shape, name .. "/noise", dtype,
    options.seed)
  local factor = tf.add(graph, tf.constant(graph, 1, name .. "/one", dtype),
    tf.mul(graph, noise, tf.constant(graph, stddev, name .. "/stddev", dtype),
    name .. "/scaled_noise", dtype), name .. "/factor", dtype)
  return tf.mul(graph, input, factor, name .. "/output", dtype)
end

Image.SpeckleNoise = Image.speckle_noise

function Image.poisson_noise(graph, input, options)
  options = options or {}
  local name = options.name or "poisson_noise"
  local dtype = options.dtype or input.dtype or "float32"
  if options.training == false then return input end
  local shape = noise_shape(input, options, name)
  local positive = tf.maximum(graph, input, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/positive", dtype)
  local standard_deviation = tf.sqrt(graph, positive,
    name .. "/standard_deviation", dtype)
  local noise = tf.random_normal(graph, shape, name .. "/noise", dtype,
    options.seed)
  noise = tf.mul(graph, noise, standard_deviation, name .. "/scaled_noise",
    dtype)
  return tf.add(graph, input, noise, name .. "/output", dtype)
end

Image.PoissonNoise = Image.poisson_noise

function Image.contrast_stretch(graph, input, options)
  options = options or {}
  local name = options.name or "contrast_stretch"
  local dtype = options.dtype or input.dtype or "float32"
  local epsilon = options.epsilon or 1e-7
  local rank = (type(options.input_shape) == "table" and
    #options.input_shape) or (type(input.shape) == "table" and #input.shape) or
    4
  local axes = rank == 4 and { 1, 2 } or { 0, 1 }
  local minimum = tf.reduce_min(graph, input, axes, name .. "/minimum", dtype,
    true)
  local maximum = tf.reduce_max(graph, input, axes, name .. "/maximum", dtype,
    true)
  local range = tf.add(graph, tf.sub(graph, maximum, minimum,
    name .. "/range", dtype), tf.constant(graph, epsilon,
    name .. "/epsilon", dtype), name .. "/safe_range", dtype)
  local shifted = tf.sub(graph, input, minimum, name .. "/shifted", dtype)
  return tf.div(graph, shifted, range, name .. "/output", dtype)
end

Image.ContrastStretch = Image.contrast_stretch

local function quality_values(graph, first, second, name, dtype)
  first = tf.cast(graph, first, first.dtype or dtype, dtype,
    name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  return first, second
end

local function flatten_quality(graph, input, name, dtype)
  return tf.reshape(graph, input, { -1 }, name, dtype)
end

function Image.mse(graph, first, second, options)
  options = options or {}
  local name = options.name or "mse"
  local dtype = options.dtype or "float32"
  first, second = quality_values(graph, first, second, name, dtype)
  local difference = tf.sub(graph, first, second, name .. "/difference",
    dtype)
  local squared = tf.square(graph, difference, name .. "/squared", dtype)
  local flat = flatten_quality(graph, squared, name .. "/flat", dtype)
  return tf.reduce_mean(graph, flat, { 0 }, name .. "/mse", dtype, false)
end

Image.MSE = Image.mse

function Image.psnr(graph, first, second, options)
  options = options or {}
  local name = options.name or "psnr"
  local dtype = options.dtype or "float32"
  local max_value = options.max_value or 1
  if type(max_value) ~= "number" or max_value <= 0 or max_value == math.huge then
    error(name .. " max_value must be finite and positive", 3)
  end
  local error_value = Image.mse(graph, first, second, { name = name .. "/mse",
    dtype = dtype })
  local safe = tf.maximum(graph, error_value, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_error", dtype)
  local ratio = tf.div(graph, tf.constant(graph, max_value, name .. "/maximum",
    dtype), tf.sqrt(graph, safe, name .. "/rmse", dtype), name .. "/ratio",
    dtype)
  local logarithm = tf.log(graph, ratio, name .. "/log", dtype)
  return tf.mul(graph, logarithm, tf.constant(graph,
    20 / math.log(10), name .. "/scale", dtype), name .. "/psnr", dtype)
end

Image.PSNR = Image.psnr

local function ssim_values(graph, first, second, name, dtype, max_value)
  local flat_first = flatten_quality(graph, first, name .. "/first_flat", dtype)
  local flat_second = flatten_quality(graph, second, name .. "/second_flat",
    dtype)
  local mean_first = tf.reduce_mean(graph, flat_first, { 0 },
    name .. "/mean_first", dtype, false)
  local mean_second = tf.reduce_mean(graph, flat_second, { 0 },
    name .. "/mean_second", dtype, false)
  local centered_first = tf.sub(graph, flat_first, mean_first,
    name .. "/centered_first", dtype)
  local centered_second = tf.sub(graph, flat_second, mean_second,
    name .. "/centered_second", dtype)
  local variance_first = tf.reduce_mean(graph, tf.square(graph,
    centered_first, name .. "/variance_first_squared", dtype), { 0 },
    name .. "/variance_first", dtype, false)
  local variance_second = tf.reduce_mean(graph, tf.square(graph,
    centered_second, name .. "/variance_second_squared", dtype), { 0 },
    name .. "/variance_second", dtype, false)
  local covariance = tf.reduce_mean(graph, tf.mul(graph, centered_first,
    centered_second, name .. "/covariance_product", dtype), { 0 },
    name .. "/covariance", dtype, false)
  local c1 = tf.constant(graph, (0.01 * max_value) ^ 2, name .. "/c1", dtype)
  local c2 = tf.constant(graph, (0.03 * max_value) ^ 2, name .. "/c2", dtype)
  local numerator = tf.mul(graph, tf.add(graph, tf.mul(graph,
    tf.constant(graph, 2, name .. "/two", dtype), tf.mul(graph, mean_first,
      mean_second, name .. "/means_product", dtype), name .. "/two_means",
    dtype), c1, name .. "/numerator_first", dtype), tf.add(graph,
    tf.mul(graph, tf.constant(graph, 2, name .. "/two_covariance", dtype),
      covariance, name .. "/two_covariance_value", dtype), c2,
    name .. "/numerator_second", dtype), name .. "/numerator", dtype)
  local denominator = tf.mul(graph, tf.add(graph, tf.add(graph,
    tf.square(graph, mean_first, name .. "/mean_first_squared", dtype),
    tf.square(graph, mean_second, name .. "/mean_second_squared", dtype),
    name .. "/means_squared_sum", dtype), c1, name .. "/denominator_first",
    dtype), tf.add(graph, tf.add(graph, variance_first, variance_second,
    name .. "/variances_sum", dtype), c2, name .. "/denominator_second", dtype),
    name .. "/denominator", dtype)
  return tf.div(graph, numerator, denominator, name .. "/ssim", dtype),
    mean_first, mean_second, variance_first, variance_second, covariance
end

function Image.ssim(graph, first, second, options)
  options = options or {}
  local name = options.name or "ssim"
  local dtype = options.dtype or "float32"
  local max_value = options.max_value or 1
  if type(max_value) ~= "number" or max_value <= 0 or max_value == math.huge then
    error(name .. " max_value must be finite and positive", 3)
  end
  first, second = quality_values(graph, first, second, name, dtype)
  return (ssim_values(graph, first, second, name, dtype, max_value))
end

Image.SSIM = Image.ssim

function Image.uqi(graph, first, second, options)
  options = options or {}
  local name = options.name or "uqi"
  local dtype = options.dtype or "float32"
  local max_value = options.max_value or 1
  first, second = quality_values(graph, first, second, name, dtype)
  local _, mean_first, mean_second, variance_first, variance_second,
    covariance = ssim_values(graph, first, second, name .. "/components", dtype,
      max_value)
  local numerator = tf.mul(graph, tf.constant(graph, 4, name .. "/four",
    dtype), tf.mul(graph, covariance, tf.mul(graph, mean_first, mean_second,
      name .. "/means", dtype), name .. "/covariance_means", dtype),
    name .. "/numerator", dtype)
  local denominator = tf.mul(graph, tf.add(graph, variance_first,
    variance_second, name .. "/variances", dtype), tf.add(graph,
    tf.square(graph, mean_first, name .. "/first_squared", dtype),
    tf.square(graph, mean_second, name .. "/second_squared", dtype),
    name .. "/means_squared", dtype), name .. "/denominator", dtype)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_denominator", dtype)
  return tf.div(graph, numerator, denominator, name .. "/uqi", dtype)
end

Image.UQI = Image.uqi

function Image.ncc(graph, first, second, options)
  options = options or {}
  local name = options.name or "ncc"
  local dtype = options.dtype or "float32"
  first, second = quality_values(graph, first, second, name, dtype)
  local flat_first = flatten_quality(graph, first, name .. "/first_flat", dtype)
  local flat_second = flatten_quality(graph, second, name .. "/second_flat",
    dtype)
  local product = tf.reduce_sum(graph, tf.mul(graph, flat_first, flat_second,
    name .. "/product", dtype), { 0 }, name .. "/dot", dtype, false)
  local first_energy = tf.reduce_sum(graph, tf.square(graph, flat_first,
    name .. "/first_squared", dtype), { 0 }, name .. "/first_energy", dtype,
    false)
  local second_energy = tf.reduce_sum(graph, tf.square(graph, flat_second,
    name .. "/second_squared", dtype), { 0 }, name .. "/second_energy", dtype,
    false)
  local denominator = tf.sqrt(graph, tf.mul(graph, first_energy, second_energy,
    name .. "/energy_product", dtype), name .. "/denominator", dtype)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_denominator", dtype)
  return tf.div(graph, product, denominator, name .. "/ncc", dtype)
end

Image.NCC = Image.ncc

function Image.solarize(graph, input, options)
  options = options or {}
  local name = options.name or "solarize"
  local dtype = options.dtype or input.dtype or "float32"
  local threshold = options.threshold or 0.5
  if type(threshold) ~= "number" or threshold < 0 or threshold > 1 then
    error(name .. " threshold must be in [0, 1]", 3)
  end
  local inverted = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    input, name .. "/inverted", dtype)
  local mask = tf.greater(graph, input, tf.constant(graph, threshold,
    name .. "/threshold", dtype), name .. "/mask", dtype)
  return tf.where(graph, mask, inverted, input, name .. "/output", dtype)
end

Image.Solarize = Image.solarize

function Image.posterize(graph, input, options)
  options = options or {}
  local name = options.name or "posterize"
  local dtype = options.dtype or input.dtype or "float32"
  local bits = options.bits or 4
  if type(bits) ~= "number" or bits % 1 ~= 0 or bits < 1 or bits > 8 then
    error(name .. " bits must be an integer in [1, 8]", 3)
  end
  local levels = tf.constant(graph, 2 ^ bits, name .. "/levels", dtype)
  local scaled = tf.mul(graph, input, levels, name .. "/scaled", dtype)
  local floored = tf.floor(graph, scaled, name .. "/floored", dtype)
  return tf.div(graph, floored, levels, name .. "/output", dtype)
end

Image.Posterize = Image.posterize

function Image.mixup(graph, first, second, options)
  options = options or {}
  local name = options.name or "mixup"
  local dtype = options.dtype or first.dtype or "float32"
  local lambda = options.lambda
  if lambda == nil then
    lambda = random_uniform_scalar(graph, 0, 1, name .. "/lambda", dtype,
      options.seed, options.seed2)
  elseif type(lambda) ~= "number" or lambda < 0 or lambda > 1 then
    error(name .. " lambda must be in [0, 1]", 3)
  else
    lambda = tf.constant(graph, lambda, name .. "/lambda", dtype)
  end
  first = tf.cast(graph, first, first.dtype or dtype, dtype, name .. "/first")
  second = tf.cast(graph, second, second.dtype or dtype, dtype,
    name .. "/second")
  local one_minus = tf.sub(graph, tf.constant(graph, 1, name .. "/one", dtype),
    lambda, name .. "/one_minus", dtype)
  return tf.add(graph, tf.mul(graph, lambda, first, name .. "/first_weighted",
    dtype), tf.mul(graph, one_minus, second, name .. "/second_weighted", dtype),
    name .. "/output", dtype)
end

Image.Mixup = Image.mixup

local function box_mask(graph, shape, box, name)
  if #shape ~= 4 then
    error(name .. " requires a static rank-4 shape", 3)
  end
  if type(box) ~= "table" or #box ~= 4 then
    error(name .. " box must be {top, left, height, width}", 3)
  end
  local top, left, height, width = box[1], box[2], box[3], box[4]
  if top < 0 or left < 0 or height < 1 or width < 1 or top + height > shape[2] or
      left + width > shape[3] then
    error(name .. " box is outside the image", 3)
  end
  local batch = {}
  for row = 1, shape[2] do
    batch[row] = {}
    for column = 1, shape[3] do
      local inside = row > top and row <= top + height and column > left and
        column <= left + width
      batch[row][column] = { inside and true or false }
    end
  end
  return tf.constant(graph, { batch }, name .. "/mask", "bool"), top, left,
    height, width
end

function Image.cutmix(graph, first, second, options)
  options = options or {}
  local name = options.name or "cutmix"
  local dtype = options.dtype or first.dtype or "float32"
  local shape = options.input_shape or first.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires options.input_shape", 3)
  end
  local mask, top, left, height, width = box_mask(graph, shape, options.box,
    name)
  local second_crop = tf.slice(graph, second, { 0, top, left, 0 },
    { shape[1], height, width, shape[4] }, name .. "/crop", dtype)
  second_crop = tf.pad(graph, second_crop, { { 0, 0 },
    { top, shape[2] - top - height }, { left, shape[3] - left - width },
    { 0, 0 } }, "CONSTANT", name .. "/padded_crop", dtype)
  return tf.where(graph, mask, second_crop, first, name .. "/output", dtype)
end

Image.CutMix = Image.cutmix

function Image.erase(graph, input, options)
  options = options or {}
  local name = options.name or "erase"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  local mask = box_mask(graph, shape, options.box, name)
  local value = tf.constant(graph, options.value or 0, name .. "/value", dtype)
  return tf.where(graph, mask, value, input, name .. "/output", dtype)
end

Image.Erase = Image.erase

function Image.laplacian(graph, input, options)
  options = options or {}
  local name = options.name or "laplacian"
  local kernel = {
    { 1, 1, 1 },
    { 1, -8, 1 },
    { 1, 1, 1 },
  }
  return convolution_filter(graph, input, kernel, name, options)
end

Image.Laplacian = Image.laplacian

local function gradient_filter(graph, input, kernel_x, kernel_y, name, options)
  local dtype = options.dtype or input.dtype or "float32"
  local gradients_x = convolution_filter(graph, input, kernel_x,
    name .. "/x", options)
  local gradients_y = convolution_filter(graph, input, kernel_y,
    name .. "/y", options)
  local squared = tf.add(graph, tf.square(graph, gradients_x,
    name .. "/x_squared", dtype), tf.square(graph, gradients_y,
    name .. "/y_squared", dtype), name .. "/squared", dtype)
  return tf.sqrt(graph, squared, name .. "/magnitude", dtype)
end

function Image.prewitt(graph, input, options)
  options = options or {}
  local name = options.name or "prewitt"
  local kernel_x = {
    { -1, 0, 1 },
    { -1, 0, 1 },
    { -1, 0, 1 },
  }
  local kernel_y = {
    { -1, -1, -1 },
    { 0, 0, 0 },
    { 1, 1, 1 },
  }
  return gradient_filter(graph, input, kernel_x, kernel_y, name, options)
end

Image.Prewitt = Image.prewitt

function Image.scharr(graph, input, options)
  options = options or {}
  local name = options.name or "scharr"
  local kernel_x = {
    { -3, 0, 3 },
    { -10, 0, 10 },
    { -3, 0, 3 },
  }
  local kernel_y = {
    { -3, -10, -3 },
    { 0, 0, 0 },
    { 3, 10, 3 },
  }
  return gradient_filter(graph, input, kernel_x, kernel_y, name, options)
end

Image.Scharr = Image.scharr

local function gaussian_blurred(graph, input, name, options)
  return Image.gaussian_filter2d(graph, input, { filter_shape = { 3, 3 },
    sigma = options.sigma or 1, padding = "SAME", name = name .. "/blur",
    dtype = options.dtype })
end

function Image.high_pass(graph, input, options)
  options = options or {}
  local name = options.name or "high_pass"
  local dtype = options.dtype or input.dtype or "float32"
  local blurred = gaussian_blurred(graph, input, name, options)
  return tf.sub(graph, input, blurred, name .. "/output", dtype)
end

Image.HighPass = Image.high_pass

function Image.unsharp_mask(graph, input, options)
  options = options or {}
  local name = options.name or "unsharp_mask"
  local dtype = options.dtype or input.dtype or "float32"
  local amount = options.amount or 1
  local blurred = gaussian_blurred(graph, input, name, options)
  local high = tf.sub(graph, input, blurred, name .. "/high", dtype)
  return tf.add(graph, input, tf.mul(graph, high, tf.constant(graph, amount,
    name .. "/amount", dtype), name .. "/scaled_high", dtype),
    name .. "/output", dtype)
end

Image.UnsharpMask = Image.unsharp_mask

local function shape_safe(input)
  return type(input.shape) == "table" and #input.shape - 1 or 3
end

local function rgb_channels(graph, input, name, dtype)
  local shape = input.shape
  local axis = 3
  if type(shape) == "table" then
    if #shape < 3 or shape[#shape] ~= 3 then
      error(name .. " requires a last dimension of size 3", 3)
    end
    axis = #shape - 1
  end
  return tf.unstack(graph, input, 3, axis, name .. "/channels", dtype)
end

function Image.rgb_to_hsl(graph, input, options)
  options = options or {}
  local name = options.name or "rgb_to_hsl"
  local dtype = options.dtype or input.dtype or "float32"
  local channels = rgb_channels(graph, input, name, dtype)
  local red, green, blue = channels[1], channels[2], channels[3]
  local maximum = tf.maximum(graph, red, tf.maximum(graph, green, blue,
    name .. "/maximum_gb", dtype), name .. "/maximum", dtype)
  local minimum = tf.minimum(graph, red, tf.minimum(graph, green, blue,
    name .. "/minimum_gb", dtype), name .. "/minimum", dtype)
  local delta = tf.sub(graph, maximum, minimum, name .. "/delta", dtype)
  local lightness = tf.div(graph, tf.add(graph, maximum, minimum,
    name .. "/sum", dtype), tf.constant(graph, 2, name .. "/two", dtype),
    name .. "/lightness", dtype)
  local denominator = tf.add(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), tf.abs(graph, tf.sub(graph, tf.mul(graph,
      lightness, tf.constant(graph, 2, name .. "/two_saturation", dtype),
      name .. "/twice_lightness", dtype), tf.constant(graph, 1,
      name .. "/one_saturation", dtype), name .. "/lightness_difference",
      dtype), name .. "/absolute", dtype), name .. "/denominator_base", dtype),
    tf.constant(graph, 1e-7, name .. "/epsilon", dtype),
    name .. "/denominator", dtype)
  local saturation = tf.div(graph, delta, denominator,
    name .. "/saturation", dtype)
  local safe_delta = tf.maximum(graph, delta, tf.constant(graph, 1e-7,
    name .. "/delta_epsilon", dtype), name .. "/safe_delta", dtype)
  local red_hue = tf.div(graph, tf.sub(graph, green, blue,
    name .. "/red_difference", dtype), safe_delta, name .. "/red_ratio", dtype)
  red_hue = tf.sub(graph, red_hue, tf.mul(graph, tf.floor(graph, tf.div(graph,
    red_hue, tf.constant(graph, 6, name .. "/six_red", dtype),
    name .. "/red_sixths", dtype), name .. "/red_floor", dtype),
    tf.constant(graph, 6, name .. "/six_red_mod", dtype), name .. "/red_mod",
    dtype), name .. "/red_hue_base", dtype)
  local green_hue = tf.add(graph, tf.div(graph, tf.sub(graph, blue, red,
    name .. "/green_difference", dtype), safe_delta, name .. "/green_ratio",
    dtype), tf.constant(graph, 2, name .. "/two_green", dtype),
    name .. "/green_hue", dtype)
  local blue_hue = tf.add(graph, tf.div(graph, tf.sub(graph, red, green,
    name .. "/blue_difference", dtype), safe_delta, name .. "/blue_ratio",
    dtype), tf.constant(graph, 4, name .. "/four_blue", dtype),
    name .. "/blue_hue", dtype)
  local hue = tf.where(graph, tf.equal(graph, maximum, red,
    name .. "/red_maximum", dtype), red_hue, tf.where(graph,
    tf.equal(graph, maximum, green, name .. "/green_maximum", dtype),
    green_hue, blue_hue, name .. "/green_or_blue", dtype),
    name .. "/hue_selected", dtype)
  hue = tf.where(graph, tf.equal(graph, delta, tf.constant(graph, 0,
    name .. "/zero_delta", dtype), name .. "/no_delta", dtype),
    tf.constant(graph, 0, name .. "/zero_hue", dtype), hue,
    name .. "/hue", dtype)
  hue = tf.div(graph, hue, tf.constant(graph, 6, name .. "/six_hue", dtype),
    name .. "/hue_normalized", dtype)
  saturation = tf.where(graph, tf.equal(graph, delta, tf.constant(graph, 0,
    name .. "/zero_delta_saturation", dtype), name .. "/no_delta_saturation",
    dtype), tf.constant(graph, 0, name .. "/zero_saturation", dtype),
    saturation, name .. "/saturation_final", dtype)
  return tf.stack(graph, { hue, saturation, lightness }, shape_safe(input),
    name .. "/output", dtype)
end

function Image.hsl_to_rgb(graph, input, options)
  options = options or {}
  local name = options.name or "hsl_to_rgb"
  local dtype = options.dtype or input.dtype or "float32"
  local channels = rgb_channels(graph, input, name, dtype)
  local hue, saturation, lightness = channels[1], channels[2], channels[3]
  local sectors = tf.mul(graph, hue, tf.constant(graph, 6,
    name .. "/six", dtype), name .. "/sectors", dtype)
  local chroma = tf.mul(graph, saturation, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), tf.abs(graph, tf.sub(graph, tf.mul(graph,
      lightness, tf.constant(graph, 2, name .. "/two_chroma", dtype),
      name .. "/twice_lightness", dtype), tf.constant(graph, 1,
      name .. "/one_chroma", dtype), name .. "/lightness_difference", dtype),
      name .. "/absolute", dtype), name .. "/chroma_base", dtype),
    name .. "/chroma", dtype)
  local sector_mod = tf.sub(graph, sectors, tf.mul(graph, tf.floor(graph,
    tf.div(graph, sectors, tf.constant(graph, 2, name .. "/two_mod", dtype),
      name .. "/halves", dtype), name .. "/sector_floor", dtype),
    tf.constant(graph, 2, name .. "/two_mod_value", dtype),
    name .. "/sector_mod_base", dtype), name .. "/sector_mod", dtype)
  local x = tf.mul(graph, chroma, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one_x", dtype), tf.abs(graph, tf.sub(graph, sector_mod,
    tf.constant(graph, 1, name .. "/one_x_value", dtype),
    name .. "/sector_mod_difference", dtype), name .. "/sector_mod_absolute",
    dtype), name .. "/x_base", dtype), name .. "/x", dtype)
  local zero = tf.constant(graph, 0, name .. "/zero", dtype)
  local red = tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 1,
    name .. "/one_sector", dtype), name .. "/red_first", dtype), chroma,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 2,
    name .. "/two_sector", dtype), name .. "/red_second", dtype), x,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 5,
    name .. "/five_sector", dtype), name .. "/red_middle", dtype), zero, chroma,
    name .. "/red_last", dtype), name .. "/red_outer", dtype),
    name .. "/red_base", dtype)
  local green = tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 1,
    name .. "/one_green", dtype), name .. "/green_first", dtype), x,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 3,
    name .. "/three_green", dtype), name .. "/green_second", dtype), chroma,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 4,
    name .. "/four_green", dtype), name .. "/green_third", dtype), x, zero,
    name .. "/green_last", dtype), name .. "/green_outer", dtype),
    name .. "/green_base", dtype)
  local blue = tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 2,
    name .. "/two_blue", dtype), name .. "/blue_first", dtype), zero,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 3,
    name .. "/three_blue", dtype), name .. "/blue_second", dtype), x,
    tf.where(graph, tf.less(graph, sectors, tf.constant(graph, 4,
    name .. "/four_blue", dtype), name .. "/blue_third", dtype), chroma, x,
    name .. "/blue_last", dtype), name .. "/blue_outer", dtype),
    name .. "/blue_base", dtype)
  local offset = tf.sub(graph, lightness, tf.div(graph, chroma,
    tf.constant(graph, 2, name .. "/two_offset", dtype), name .. "/half_chroma",
    dtype), name .. "/offset", dtype)
  return tf.stack(graph, { tf.add(graph, red, offset, name .. "/red", dtype),
    tf.add(graph, green, offset, name .. "/green", dtype),
    tf.add(graph, blue, offset, name .. "/blue", dtype) },
    shape_safe(input), name .. "/output", dtype)
end

local function xyz_to_lab_values(graph, input, name, dtype)
  local channels = rgb_channels(graph, input, name, dtype)
  local x = tf.div(graph, channels[1], tf.constant(graph, 0.95047,
    name .. "/white_x", dtype), name .. "/x_value", dtype)
  local y = channels[2]
  local z = tf.div(graph, channels[3], tf.constant(graph, 1.08883,
    name .. "/white_z", dtype), name .. "/z_value", dtype)
  local function transform(value, label)
    local cube = tf.pow(graph, value, tf.constant(graph, 1 / 3,
      name .. "/" .. label .. "_exponent", dtype), name .. "/" .. label ..
      "_cube", dtype)
    local linear = tf.add(graph, tf.mul(graph, value, tf.constant(graph,
      7.787, name .. "/" .. label .. "_slope", dtype), name .. "/" .. label ..
      "_scaled", dtype), tf.constant(graph, 16 / 116, name .. "/" .. label ..
      "_offset", dtype), name .. "/" .. label .. "_linear", dtype)
    return tf.where(graph, tf.greater(graph, value, tf.constant(graph,
      0.008856, name .. "/" .. label .. "_threshold", dtype),
      name .. "/" .. label .. "_above", dtype), cube, linear,
      name .. "/" .. label, dtype)
  end
  local fx, fy, fz = transform(x, "x"), transform(y, "y"), transform(z, "z")
  local lightness = tf.sub(graph, tf.mul(graph, tf.constant(graph, 116,
    name .. "/116", dtype), fy, name .. "/lightness_scaled", dtype),
    tf.constant(graph, 16, name .. "/16", dtype), name .. "/lightness", dtype)
  local a = tf.mul(graph, tf.constant(graph, 500, name .. "/500", dtype),
    tf.sub(graph, fx, fy, name .. "/a_difference", dtype), name .. "/a", dtype)
  local b = tf.mul(graph, tf.constant(graph, 200, name .. "/200", dtype),
    tf.sub(graph, fy, fz, name .. "/b_difference", dtype), name .. "/b", dtype)
  return tf.stack(graph, { lightness, a, b }, shape_safe(input),
    name .. "/lab", dtype)
end

function Image.rgb_to_lab(graph, input, options)
  options = options or {}
  local name = options.name or "rgb_to_lab"
  local dtype = options.dtype or input.dtype or "float32"
  local xyz = Image.rgb_to_xyz(graph, input, name .. "/xyz")
  return xyz_to_lab_values(graph, xyz, name, dtype)
end

Image.RGBToHSL = Image.rgb_to_hsl

Image.HSLToRGB = Image.hsl_to_rgb

Image.RGBToLAB = Image.rgb_to_lab

local function lab_to_xyz_values(graph, input, name, dtype)
  local channels = rgb_channels(graph, input, name, dtype)
  local lightness, a, b = channels[1], channels[2], channels[3]
  local fy = tf.div(graph, tf.add(graph, lightness, tf.constant(graph, 16,
    name .. "/16", dtype), name .. "/fy_sum", dtype), tf.constant(graph, 116,
    name .. "/116", dtype), name .. "/fy", dtype)
  local fx = tf.add(graph, fy, tf.div(graph, a, tf.constant(graph, 500,
    name .. "/500", dtype), name .. "/a_scaled", dtype), name .. "/fx", dtype)
  local fz = tf.sub(graph, fy, tf.div(graph, b, tf.constant(graph, 200,
    name .. "/200", dtype), name .. "/b_scaled", dtype), name .. "/fz", dtype)
  local function inverse(value, label)
    local cube = tf.pow(graph, value, tf.constant(graph, 3,
      name .. "/" .. label .. "_exponent", dtype), name .. "/" .. label ..
      "_cube", dtype)
    local linear = tf.div(graph, tf.sub(graph, value, tf.constant(graph,
      16 / 116, name .. "/" .. label .. "_offset", dtype),
      name .. "/" .. label .. "_linear_difference", dtype), tf.constant(graph,
      7.787, name .. "/" .. label .. "_slope", dtype), name .. "/" .. label ..
      "_linear", dtype)
    return tf.where(graph, tf.greater(graph, value, tf.constant(graph,
      0.206893, name .. "/" .. label .. "_threshold", dtype),
      name .. "/" .. label .. "_above", dtype), cube, linear,
      name .. "/" .. label, dtype)
  end
  local x = tf.mul(graph, inverse(fx, "x"), tf.constant(graph, 0.95047,
    name .. "/white_x", dtype), name .. "/x_value", dtype)
  local y = inverse(fy, "y")
  local z = tf.mul(graph, inverse(fz, "z"), tf.constant(graph, 1.08883,
    name .. "/white_z", dtype), name .. "/z_value", dtype)
  return tf.stack(graph, { x, y, z }, shape_safe(input), name .. "/xyz", dtype)
end

function Image.lab_to_rgb(graph, input, options)
  options = options or {}
  local name = options.name or "lab_to_rgb"
  local dtype = options.dtype or input.dtype or "float32"
  local xyz = lab_to_xyz_values(graph, input, name, dtype)
  return Image.xyz_to_rgb(graph, xyz, name .. "/rgb")
end

Image.LABToRGB = Image.lab_to_rgb

function Image.luminance(graph, input, options)
  options = options or {}
  local name = options.name or "luminance"
  local dtype = options.dtype or input.dtype or "float32"
  local channels = rgb_channels(graph, input, name, dtype)
  local values = tf.add(graph, tf.add(graph, tf.mul(graph, channels[1],
    tf.constant(graph, 0.2126, name .. "/red_weight", dtype),
    name .. "/red", dtype), tf.mul(graph, channels[2], tf.constant(graph,
      0.7152, name .. "/green_weight", dtype), name .. "/green", dtype),
    name .. "/green_sum", dtype), tf.mul(graph, channels[3], tf.constant(graph,
      0.0722, name .. "/blue_weight", dtype), name .. "/blue", dtype),
    name .. "/sum", dtype)
  local axis = type(input.shape) == "table" and #input.shape - 2 or 2
  return tf.reduce_sum(graph, values, { axis }, name .. "/output", dtype,
    false)
end

Image.Luminance = Image.luminance

local function luv_transform(graph, value, name, dtype)
  local cube = tf.pow(graph, value, tf.constant(graph, 1 / 3,
    name .. "/exponent", dtype), name .. "/cube", dtype)
  local linear = tf.add(graph, tf.mul(graph, value, tf.constant(graph, 7.787,
    name .. "/slope", dtype), name .. "/scaled", dtype), tf.constant(graph,
    16 / 116, name .. "/offset", dtype), name .. "/linear", dtype)
  return tf.where(graph, tf.greater(graph, value, tf.constant(graph, 0.008856,
    name .. "/threshold", dtype), name .. "/above", dtype), cube, linear,
    name, dtype)
end

local function luv_inverse(graph, value, name, dtype)
  local cube = tf.pow(graph, value, tf.constant(graph, 3,
    name .. "/exponent", dtype), name .. "/cube", dtype)
  local linear = tf.div(graph, tf.sub(graph, value, tf.constant(graph,
    16 / 116, name .. "/offset", dtype), name .. "/linear_difference", dtype),
    tf.constant(graph, 7.787, name .. "/slope", dtype), name .. "/linear", dtype)
  return tf.where(graph, tf.greater(graph, value, tf.constant(graph, 0.206893,
    name .. "/threshold", dtype), name .. "/above", dtype), cube, linear,
    name, dtype)
end

local function xyz_to_luv_values(graph, input, name, dtype)
  local channels = rgb_channels(graph, input, name, dtype)
  local x, y, z = channels[1], channels[2], channels[3]
  local denominator = tf.add(graph, tf.add(graph, x, tf.mul(graph, y,
    tf.constant(graph, 15, name .. "/fifteen", dtype), name .. "/fifteen_y",
    dtype), name .. "/xy", dtype), tf.mul(graph, z, tf.constant(graph, 3,
    name .. "/three", dtype), name .. "/three_z", dtype), name .. "/denominator",
    dtype)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_denominator", dtype)
  local u_prime = tf.div(graph, tf.mul(graph, x, tf.constant(graph, 4,
    name .. "/four", dtype), name .. "/four_x", dtype), denominator,
    name .. "/u_prime", dtype)
  local v_prime = tf.div(graph, tf.mul(graph, y, tf.constant(graph, 9,
    name .. "/nine", dtype), name .. "/nine_y", dtype), denominator,
    name .. "/v_prime", dtype)
  local white_denominator = 0.95047 + 15 + 3 * 1.08883
  local white_u = 4 * 0.95047 / white_denominator
  local white_v = 9 / white_denominator
  local fy = luv_transform(graph, y, name .. "/y_transform", dtype)
  local lightness = tf.sub(graph, tf.mul(graph, fy, tf.constant(graph, 116,
    name .. "/116", dtype), name .. "/lightness_scaled", dtype),
    tf.constant(graph, 16, name .. "/16", dtype), name .. "/lightness", dtype)
  local thirteen_l = tf.mul(graph, lightness, tf.constant(graph, 13,
    name .. "/thirteen", dtype), name .. "/thirteen_lightness", dtype)
  local u = tf.mul(graph, thirteen_l, tf.sub(graph, u_prime, tf.constant(graph,
    white_u, name .. "/white_u", dtype), name .. "/u_difference", dtype),
    name .. "/u", dtype)
  local v = tf.mul(graph, thirteen_l, tf.sub(graph, v_prime, tf.constant(graph,
    white_v, name .. "/white_v", dtype), name .. "/v_difference", dtype),
    name .. "/v", dtype)
  return tf.stack(graph, { lightness, u, v }, shape_safe(input),
    name .. "/luv", dtype)
end

function Image.xyz_to_luv(graph, input, options)
  options = options or {}
  local name = options.name or "xyz_to_luv"
  local dtype = options.dtype or input.dtype or "float32"
  return xyz_to_luv_values(graph, input, name, dtype)
end

Image.XYZToLUV = Image.xyz_to_luv

local function luv_to_xyz_values(graph, input, name, dtype)
  local channels = rgb_channels(graph, input, name, dtype)
  local lightness, u, v = channels[1], channels[2], channels[3]
  local white_denominator = 0.95047 + 15 + 3 * 1.08883
  local white_u = 4 * 0.95047 / white_denominator
  local white_v = 9 / white_denominator
  local thirteen_l = tf.mul(graph, lightness, tf.constant(graph, 13,
    name .. "/thirteen", dtype), name .. "/thirteen_lightness", dtype)
  thirteen_l = tf.maximum(graph, thirteen_l, tf.constant(graph, 1e-7,
    name .. "/epsilon", dtype), name .. "/safe_thirteen", dtype)
  local u_prime = tf.add(graph, tf.div(graph, u, thirteen_l,
    name .. "/u_scaled", dtype), tf.constant(graph, white_u,
    name .. "/white_u", dtype), name .. "/u_prime", dtype)
  local v_prime = tf.add(graph, tf.div(graph, v, thirteen_l,
    name .. "/v_scaled", dtype), tf.constant(graph, white_v,
    name .. "/white_v", dtype), name .. "/v_prime", dtype)
  local safe_v = tf.maximum(graph, v_prime, tf.constant(graph, 1e-7,
    name .. "/v_epsilon", dtype), name .. "/safe_v", dtype)
  local fy = luv_inverse(graph, tf.div(graph, tf.add(graph, lightness,
    tf.constant(graph, 16, name .. "/16", dtype), name .. "/fy_sum", dtype),
    tf.constant(graph, 116, name .. "/116", dtype), name .. "/fy", dtype),
    name .. "/fy_inverse", dtype)
  local y = fy
  local x = tf.div(graph, tf.mul(graph, y, tf.mul(graph, u_prime,
    tf.constant(graph, 9, name .. "/nine_x", dtype), name .. "/nine_u", dtype),
    name .. "/x_numerator", dtype), tf.mul(graph, safe_v,
    tf.constant(graph, 4, name .. "/four_x", dtype), name .. "/x_denominator",
    dtype), name .. "/x", dtype)
  local z_numerator = tf.sub(graph, tf.sub(graph, tf.constant(graph, 12,
    name .. "/twelve", dtype), tf.mul(graph, u_prime, tf.constant(graph, 3,
    name .. "/three_z", dtype), name .. "/three_u", dtype),
    name .. "/z_first", dtype), tf.mul(graph, safe_v, tf.constant(graph, 20,
    name .. "/twenty", dtype), name .. "/twenty_v", dtype), name .. "/z_second",
    dtype)
  local z = tf.div(graph, tf.mul(graph, y, z_numerator, name .. "/z_numerator",
    dtype), tf.mul(graph, safe_v, tf.constant(graph, 4, name .. "/four_z",
    dtype), name .. "/z_denominator", dtype), name .. "/z", dtype)
  local zero_mask = tf.equal(graph, lightness, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/zero_lightness", dtype)
  x = tf.where(graph, zero_mask, tf.constant(graph, 0, name .. "/zero_x",
    dtype), x, name .. "/x_zeroed", dtype)
  y = tf.where(graph, zero_mask, tf.constant(graph, 0, name .. "/zero_y",
    dtype), y, name .. "/y_zeroed", dtype)
  z = tf.where(graph, zero_mask, tf.constant(graph, 0, name .. "/zero_z",
    dtype), z, name .. "/z_zeroed", dtype)
  return tf.stack(graph, { x, y, z }, shape_safe(input), name .. "/xyz", dtype)
end

function Image.luv_to_xyz(graph, input, options)
  options = options or {}
  local name = options.name or "luv_to_xyz"
  local dtype = options.dtype or input.dtype or "float32"
  return luv_to_xyz_values(graph, input, name, dtype)
end

Image.LUVToXYZ = Image.luv_to_xyz

function Image.rgb_to_luv(graph, input, options)
  options = options or {}
  local name = options.name or "rgb_to_luv"
  local dtype = options.dtype or input.dtype or "float32"
  local xyz = Image.rgb_to_xyz(graph, input, name .. "/xyz")
  return xyz_to_luv_values(graph, xyz, name, dtype)
end

Image.RGBToLUV = Image.rgb_to_luv

function Image.luv_to_rgb(graph, input, options)
  options = options or {}
  local name = options.name or "luv_to_rgb"
  local dtype = options.dtype or input.dtype or "float32"
  local xyz = luv_to_xyz_values(graph, input, name, dtype)
  return Image.xyz_to_rgb(graph, xyz, name .. "/rgb")
end

Image.LUVToRGB = Image.luv_to_rgb

function Image.lab_to_luv(graph, input, options)
  options = options or {}
  local name = options.name or "lab_to_luv"
  local dtype = options.dtype or input.dtype or "float32"
  local xyz = lab_to_xyz_values(graph, input, name .. "/xyz", dtype)
  return xyz_to_luv_values(graph, xyz, name, dtype)
end

Image.LABToLUV = Image.lab_to_luv

function Image.mae(graph, first, second, options)
  options = options or {}
  local name = options.name or "mae"
  local dtype = options.dtype or "float32"
  first, second = quality_values(graph, first, second, name, dtype)
  local absolute = tf.abs(graph, tf.sub(graph, first, second,
    name .. "/difference", dtype), name .. "/absolute", dtype)
  local flat = flatten_quality(graph, absolute, name .. "/flat", dtype)
  return tf.reduce_mean(graph, flat, { 0 }, name .. "/mae", dtype, false)
end

Image.MAE = Image.mae

function Image.rmse(graph, first, second, options)
  options = options or {}
  local name = options.name or "rmse"
  local dtype = options.dtype or "float32"
  local error_value = Image.mse(graph, first, second, { name = name .. "/mse",
    dtype = dtype })
  return tf.sqrt(graph, error_value, name .. "/rmse", dtype)
end

Image.RMSE = Image.rmse

local function acos(graph, input, name, dtype)
  local desc = graph:new_operation("Acos", name)
  desc:add_input(input)
  desc:set_type("T", dtype)
  return desc:finish()
end

function Image.sam(graph, first, second, options)
  options = options or {}
  local name = options.name or "sam"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or first.shape
  if type(shape) ~= "table" or #shape < 2 then
    error(name .. " requires options.input_shape", 3)
  end
  local channels = shape[#shape]
  first, second = quality_values(graph, first, second, name, dtype)
  local flat_first = tf.reshape(graph, first, { -1, channels },
    name .. "/first_flat", dtype)
  local flat_second = tf.reshape(graph, second, { -1, channels },
    name .. "/second_flat", dtype)
  local dot = tf.reduce_sum(graph, tf.mul(graph, flat_first, flat_second,
    name .. "/product", dtype), { 1 }, name .. "/dot", dtype, false)
  local first_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    flat_first, name .. "/first_squared", dtype), { 1 },
    name .. "/first_norm", dtype, false), name .. "/first_length", dtype)
  local second_norm = tf.sqrt(graph, tf.reduce_sum(graph, tf.square(graph,
    flat_second, name .. "/second_squared", dtype), { 1 },
    name .. "/second_norm", dtype, false), name .. "/second_length", dtype)
  local denominator = tf.maximum(graph, tf.mul(graph, first_norm, second_norm,
    name .. "/norm_product", dtype), tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_denominator", dtype)
  local cosine = tf.div(graph, dot, denominator, name .. "/cosine", dtype)
  cosine = tf.maximum(graph, tf.minimum(graph, cosine, tf.constant(graph, 1,
    name .. "/one", dtype), name .. "/clipped_high", dtype),
    tf.constant(graph, -1, name .. "/minus_one", dtype),
    name .. "/clipped_low", dtype)
  local angles = acos(graph, cosine, name .. "/angles", dtype)
  return tf.reduce_mean(graph, angles, { 0 }, name .. "/sam", dtype, false)
end

Image.SAM = Image.sam

function Image.ergas(graph, first, second, options)
  options = options or {}
  local name = options.name or "ergas"
  local dtype = options.dtype or "float32"
  local shape = options.input_shape or first.shape
  if type(shape) ~= "table" or #shape < 2 then
    error(name .. " requires options.input_shape", 3)
  end
  local channels = shape[#shape]
  local ratio = options.ratio or 1
  first, second = quality_values(graph, first, second, name, dtype)
  local flat_first = tf.reshape(graph, first, { -1, channels },
    name .. "/first_flat", dtype)
  local flat_second = tf.reshape(graph, second, { -1, channels },
    name .. "/second_flat", dtype)
  local difference = tf.sub(graph, flat_first, flat_second,
    name .. "/difference", dtype)
  local mse = tf.reduce_mean(graph, tf.square(graph, difference,
    name .. "/squared", dtype), { 0 }, name .. "/mse", dtype, false)
  local means = tf.reduce_mean(graph, flat_first, { 0 }, name .. "/means",
    dtype, false)
  means = tf.maximum(graph, tf.abs(graph, means, name .. "/mean_absolute",
    dtype), tf.constant(graph, 1e-12, name .. "/epsilon", dtype),
    name .. "/safe_means", dtype)
  local normalized = tf.div(graph, tf.sqrt(graph, mse, name .. "/rmse", dtype),
    means, name .. "/normalized", dtype)
  local average = tf.reduce_mean(graph, tf.square(graph, normalized,
    name .. "/normalized_squared", dtype), { 0 }, name .. "/average", dtype,
    false)
  return tf.mul(graph, tf.constant(graph, 100 * ratio, name .. "/scale", dtype),
    tf.sqrt(graph, average, name .. "/root", dtype), name .. "/ergas", dtype)
end

Image.ERGAS = Image.ergas

function Image.scc(graph, first, second, options)
  options = options or {}
  local name = options.name or "scc"
  local dtype = options.dtype or "float32"
  first, second = quality_values(graph, first, second, name, dtype)
  local flat_first = flatten_quality(graph, first, name .. "/first_flat", dtype)
  local flat_second = flatten_quality(graph, second, name .. "/second_flat",
    dtype)
  local mean_first = tf.reduce_mean(graph, flat_first, { 0 },
    name .. "/mean_first", dtype, false)
  local mean_second = tf.reduce_mean(graph, flat_second, { 0 },
    name .. "/mean_second", dtype, false)
  local centered_first = tf.sub(graph, flat_first, mean_first,
    name .. "/centered_first", dtype)
  local centered_second = tf.sub(graph, flat_second, mean_second,
    name .. "/centered_second", dtype)
  local covariance = tf.reduce_mean(graph, tf.mul(graph, centered_first,
    centered_second, name .. "/covariance_product", dtype), { 0 },
    name .. "/covariance", dtype, false)
  local variance_first = tf.reduce_mean(graph, tf.square(graph,
    centered_first, name .. "/variance_first_squared", dtype), { 0 },
    name .. "/variance_first", dtype, false)
  local variance_second = tf.reduce_mean(graph, tf.square(graph,
    centered_second, name .. "/variance_second_squared", dtype), { 0 },
    name .. "/variance_second", dtype, false)
  local denominator = tf.sqrt(graph, tf.mul(graph, variance_first,
    variance_second, name .. "/variance_product", dtype),
    name .. "/denominator", dtype)
  denominator = tf.maximum(graph, denominator, tf.constant(graph, 1e-12,
    name .. "/epsilon", dtype), name .. "/safe_denominator", dtype)
  return tf.div(graph, covariance, denominator, name .. "/scc", dtype)
end

Image.SCC = Image.scc

function Image.zoom(graph, input, factor, options)
  options = options or {}
  local name = options.name or "zoom"
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  if type(factor) ~= "number" or factor <= 0 then
    error(name .. " factor must be positive", 3)
  end
  if factor >= 1 then
    local fraction = 1 / factor
    local offset = (1 - fraction) / 2
    local boxes = tf.constant(graph, { { offset, offset, 1 - offset,
      1 - offset } }, name .. "/boxes", dtype)
    local box_ind = tf.constant(graph, { 0 }, name .. "/box_ind", "int32")
    return Image.crop_and_resize(graph, input, boxes, box_ind,
      { shape[2], shape[3] }, { name = name .. "/crop", dtype = dtype })
  end
  local new_height = math.max(1, math.floor(shape[2] * factor))
  local new_width = math.max(1, math.floor(shape[3] * factor))
  local resized = Image.bilinear_resize(graph, input, new_height, new_width,
    name .. "/resize", { dtype = dtype })
  local offset_height = math.floor((shape[2] - new_height) / 2)
  local offset_width = math.floor((shape[3] - new_width) / 2)
  return Image.pad_to_bounding_box(graph, resized, offset_height, offset_width,
    shape[2], shape[3], { name = name .. "/pad", dtype = dtype,
      input_shape = { shape[1], new_height, new_width, shape[4] } })
end

Image.Zoom = Image.zoom

function Image.zoom_to_fit(graph, input, height, width, options)
  options = options or {}
  return Image.resize_with_pad(graph, input, height, width,
    { name = options.name or "zoom_to_fit", dtype = options.dtype,
      input_shape = options.input_shape })
end

Image.ZoomToFit = Image.zoom_to_fit

function Image.pad_to_square(graph, input, options)
  options = options or {}
  local name = options.name or "pad_to_square"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  local size = math.max(shape[2], shape[3])
  return Image.resize_with_pad(graph, input, size, size, { name = name,
    dtype = options.dtype, input_shape = shape })
end

Image.PadToSquare = Image.pad_to_square

function Image.center_crop_to_size(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "center_crop_to_size"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  if type(height) ~= "number" or type(width) ~= "number" or height < 1 or
      width < 1 or height > shape[2] or width > shape[3] then
    error(name .. " crop size must fit inside the image", 3)
  end
  local offset_height = math.floor((shape[2] - height) / 2)
  local offset_width = math.floor((shape[3] - width) / 2)
  return Image.crop_to_bounding_box(graph, input, offset_height, offset_width,
    height, width, { name = name, input_shape = shape, dtype = options.dtype })
end

Image.CenterCropToSize = Image.center_crop_to_size

function Image.crop_to_size(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "crop_to_size"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  return Image.crop_to_bounding_box(graph, input, options.offset_height or 0,
    options.offset_width or 0, height, width, { name = name,
      input_shape = shape, dtype = options.dtype })
end

Image.CropToSize = Image.crop_to_size

local function padding_table(top, bottom, left, right, name)
  for label, value in pairs({ top = top, bottom = bottom, left = left,
      right = right }) do
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error(name .. " " .. label .. " padding must be non-negative", 3)
    end
  end
  return { { 0, 0 }, { top, bottom }, { left, right }, { 0, 0 } }
end

local function spatial_pad(graph, input, top, bottom, left, right, mode,
    options, name)
  local dtype = options.dtype or input.dtype or "float32"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  return tf.pad(graph, input, padding_table(top, bottom, left, right, name),
    mode, name, dtype)
end

function Image.pad_constant(graph, input, top, bottom, left, right, options)
  options = options or {}
  local name = options.name or "pad_constant"
  return spatial_pad(graph, input, top, bottom, left, right, "CONSTANT",
    options, name)
end

Image.PadConstant = Image.pad_constant

function Image.pad_reflect(graph, input, top, bottom, left, right, options)
  options = options or {}
  local name = options.name or "pad_reflect"
  return spatial_pad(graph, input, top, bottom, left, right, "REFLECT",
    options, name)
end

Image.PadReflect = Image.pad_reflect

function Image.pad_symmetric(graph, input, top, bottom, left, right, options)
  options = options or {}
  local name = options.name or "pad_symmetric"
  return spatial_pad(graph, input, top, bottom, left, right, "SYMMETRIC",
    options, name)
end

Image.PadSymmetric = Image.pad_symmetric

function Image.pad_to_size(graph, input, height, width, options)
  options = options or {}
  local name = options.name or "pad_to_size"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  if type(height) ~= "number" or type(width) ~= "number" or height < shape[2] or
      width < shape[3] then
    error(name .. " target size must contain the image", 3)
  end
  local extra_height = height - shape[2]
  local extra_width = width - shape[3]
  local top = math.floor(extra_height / 2)
  local left = math.floor(extra_width / 2)
  return spatial_pad(graph, input, top, extra_height - top, left,
    extra_width - left, "CONSTANT", {
      name = name, dtype = options.dtype, input_shape = shape,
    }, name)
end

Image.PadToSize = Image.pad_to_size

function Image.pad_to_aspect_ratio(graph, input, ratio, options)
  options = options or {}
  local name = options.name or "pad_to_aspect_ratio"
  local shape = options.input_shape or input.shape
  if type(shape) ~= "table" or #shape ~= 4 then
    error(name .. " requires a rank-4 input_shape", 3)
  end
  if type(ratio) ~= "number" or ratio <= 0 then
    error(name .. " ratio must be positive", 3)
  end
  local current = shape[3] / shape[2]
  local height, width = shape[2], shape[3]
  if current < ratio then
    width = math.ceil(height * ratio)
  else
    height = math.ceil(width / ratio)
  end
  return Image.pad_to_size(graph, input, height, width, {
    name = name, dtype = options.dtype, input_shape = shape,
  })
end

Image.PadToAspectRatio = Image.pad_to_aspect_ratio

local function affine_vector(matrix, name)
  if type(matrix) ~= "table" or #matrix ~= 2 then
    error(name .. " matrix must be 2x3", 3)
  end
  for _, row in ipairs(matrix) do
    if type(row) ~= "table" or #row ~= 3 then
      error(name .. " matrix must be 2x3", 3)
    end
  end
  return { matrix[1][1], matrix[1][2], matrix[1][3], matrix[2][1],
    matrix[2][2], matrix[2][3], 0, 0 }
end

local function perspective_vector(matrix, name)
  if type(matrix) ~= "table" or #matrix ~= 3 then
    error(name .. " matrix must be 3x3", 3)
  end
  for _, row in ipairs(matrix) do
    if type(row) ~= "table" or #row ~= 3 then
      error(name .. " matrix must be 3x3", 3)
    end
  end
  local divisor = matrix[3][3]
  if divisor == 0 then error(name .. " matrix cannot have zero m33", 3) end
  return { matrix[1][1] / divisor, matrix[1][2] / divisor,
    matrix[1][3] / divisor, matrix[2][1] / divisor, matrix[2][2] / divisor,
    matrix[2][3] / divisor, matrix[3][1] / divisor, matrix[3][2] / divisor }
end

function Image.affine_transform(graph, input, matrix, options)
  options = options or {}
  local name = options.name or "affine_transform"
  return Image.transform(graph, input, affine_vector(matrix, name), {
    name = name, dtype = options.dtype, input_shape = options.input_shape,
    rank = options.rank,
  })
end

Image.AffineTransform = Image.affine_transform

function Image.perspective_transform(graph, input, matrix, options)
  options = options or {}
  local name = options.name or "perspective_transform"
  return Image.transform(graph, input, perspective_vector(matrix, name), {
    name = name, dtype = options.dtype, input_shape = options.input_shape,
    rank = options.rank,
  })
end

Image.PerspectiveTransform = Image.perspective_transform

function Image.translation_matrix(translation_x, translation_y)
  if type(translation_x) ~= "number" or type(translation_y) ~= "number" then
    error("translation_matrix requires numeric offsets", 2)
  end
  return { { 1, 0, translation_x }, { 0, 1, translation_y }, { 0, 0, 1 } }
end

Image.TranslationMatrix = Image.translation_matrix

function Image.rotation_matrix(angle, options)
  options = options or {}
  if type(angle) ~= "number" then
    error("rotation_matrix requires a numeric angle", 2)
  end
  local cosine = math.cos(angle)
  local sine = math.sin(angle)
  local scale = options.scale or 1
  local translation_x = options.translation_x or 0
  local translation_y = options.translation_y or 0
  return {
    { scale * cosine, -scale * sine, translation_x },
    { scale * sine, scale * cosine, translation_y },
    { 0, 0, 1 },
  }
end

Image.RotationMatrix = Image.rotation_matrix

function Image.affine_matrix(options)
  options = options or {}
  local scale_x = options.scale_x or 1
  local scale_y = options.scale_y or 1
  local shear = options.shear or 0
  local angle = options.rotation or 0
  local cosine = math.cos(angle)
  local sine = math.sin(angle)
  local translation_x = options.translation_x or 0
  local translation_y = options.translation_y or 0
  return {
    { scale_x * cosine, -scale_y * sine + shear, translation_x },
    { scale_x * sine, scale_y * cosine, translation_y },
    { 0, 0, 1 },
  }
end

Image.AffineMatrix = Image.affine_matrix

return Image
