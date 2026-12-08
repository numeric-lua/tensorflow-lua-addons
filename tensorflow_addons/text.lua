local tf = require("tensorflow")

local Text = {}

local function input_shape(inputs, options, name)
  local shape = options.input_shape or inputs.shape
  if type(shape) ~= "table" or #shape ~= 3 then
    error(name .. " requires a static rank-3 input shape", 3)
  end
  for _, value in ipairs(shape) do
    if type(value) ~= "number" or value < 1 then
      error(name .. " requires static positive dimensions", 3)
    end
  end
  return shape
end

local function batch_column(graph, batch, steps, name)
  local values = tf.range(graph, 0, batch, 1, name .. "/batch_range",
    "int32")
  values = tf.reshape(graph, values, { batch, 1 }, name .. "/column", "int32")
  return tf.tile(graph, values, { 1, steps }, name .. "/tile", "int32")
end

local function gather_tag_scores(graph, tag_indices, inputs, batch, steps,
    name, dtype)
  local batch_indices = batch_column(graph, batch, steps, name)
  batch_indices = tf.reshape(graph, batch_indices, { batch * steps, 1 },
    name .. "/batch_flat", "int32")
  local time_indices = tf.reshape(graph, tf.range(graph, 0, steps, 1,
    name .. "/gather_time_range", "int32"), { 1, steps },
    name .. "/time_row", "int32")
  time_indices = tf.tile(graph, time_indices, { batch, 1 },
    name .. "/time_tile", "int32")
  time_indices = tf.reshape(graph, time_indices, { batch * steps, 1 },
    name .. "/time_flat", "int32")
  local tags = tf.cast(graph, tag_indices, tag_indices.dtype or "int32",
    "int32", name .. "/tags")
  tags = tf.reshape(graph, tags, { batch * steps, 1 }, name .. "/tags_flat",
    "int32")
  local indices = tf.concat(graph, { batch_indices, time_indices, tags }, 1,
    name .. "/indices", "int32")
  local scores = tf.gather_nd(graph, inputs, indices, name .. "/scores", dtype,
    "int32")
  return tf.reshape(graph, scores, { batch, steps }, name .. "/matrix", dtype)
end

local function time_mask(graph, lengths, batch, steps, name)
  local times = tf.range(graph, 0, steps, 1, name .. "/mask_time_range",
    "int32")
  times = tf.reshape(graph, times, { 1, steps }, name .. "/times", "int32")
  lengths = tf.reshape(graph, tf.cast(graph, lengths,
    lengths.dtype or "int32", "int32", name .. "/lengths_cast"), { batch, 1 },
    name .. "/lengths", "int32")
  return tf.less(graph, times, lengths, name .. "/mask", "int32")
end

function Text.crf_unary_score(graph, tag_indices, sequence_lengths, inputs,
    options)
  options = options or {}
  local name = options.name or "crf_unary_score"
  local dtype = options.dtype or inputs.dtype or "float32"
  local shape = input_shape(inputs, options, name)
  local batch, steps = shape[1], shape[2]
  local scores = gather_tag_scores(graph, tag_indices, inputs, batch, steps,
    name, dtype)
  local mask = time_mask(graph, sequence_lengths, batch, steps, name)
  scores = tf.where(graph, mask, scores, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/masked", dtype)
  return tf.reduce_sum(graph, scores, { 1 }, name .. "/unary_score", dtype,
    false)
end

function Text.crf_binary_score(graph, tag_indices, sequence_lengths,
    transition_params, options)
  options = options or {}
  local name = options.name or "crf_binary_score"
  local dtype = options.dtype or transition_params.dtype or "float32"
  local shape = options.input_shape or tag_indices.shape
  if type(shape) ~= "table" or #shape ~= 2 then
    error(name .. " requires a static rank-2 tag shape", 3)
  end
  local batch, steps = shape[1], shape[2]
  local pairs = steps - 1
  if pairs < 1 then
    return tf.zeros(graph, { batch }, name .. "/binary_score", dtype)
  end
  local left = tf.slice(graph, tag_indices, { 0, 0 }, { batch, pairs },
    name .. "/left", tag_indices.dtype or "int32")
  local right = tf.slice(graph, tag_indices, { 0, 1 }, { batch, pairs },
    name .. "/right", tag_indices.dtype or "int32")
  left = tf.reshape(graph, tf.cast(graph, left, left.dtype or "int32",
    "int32", name .. "/left_cast"), { batch * pairs, 1 },
    name .. "/left_flat", "int32")
  right = tf.reshape(graph, tf.cast(graph, right, right.dtype or "int32",
    "int32", name .. "/right_cast"), { batch * pairs, 1 },
    name .. "/right_flat", "int32")
  local indices = tf.concat(graph, { left, right }, 1, name .. "/indices",
    "int32")
  local scores = tf.gather_nd(graph, transition_params, indices,
    name .. "/scores", dtype, "int32")
  scores = tf.reshape(graph, scores, { batch, pairs }, name .. "/matrix", dtype)
  local mask = time_mask(graph, sequence_lengths, batch, pairs, name)
  scores = tf.where(graph, mask, scores, tf.constant(graph, 0,
    name .. "/zero", dtype), name .. "/masked", dtype)
  return tf.reduce_sum(graph, scores, { 1 }, name .. "/binary_score", dtype,
    false)
end

function Text.crf_sequence_score(graph, inputs, tag_indices, sequence_lengths,
    transition_params, options)
  options = options or {}
  local name = options.name or "crf_sequence_score"
  local dtype = options.dtype or inputs.dtype or "float32"
  local unary = Text.crf_unary_score(graph, tag_indices, sequence_lengths,
    inputs, { name = name .. "/unary", dtype = dtype,
      input_shape = options.input_shape })
  local tag_shape = options.tag_shape or tag_indices.shape
  if tag_shape == nil and type(options.input_shape) == "table" then
    tag_shape = { options.input_shape[1], options.input_shape[2] }
  end
  local binary = Text.crf_binary_score(graph, tag_indices, sequence_lengths,
    transition_params, { name = name .. "/binary", dtype = dtype,
      input_shape = tag_shape })
  return tf.add(graph, unary, binary, name .. "/score", dtype)
end

local function time_slice(graph, inputs, index, batch, channels, name, dtype)
  return tf.reshape(graph, tf.slice(graph, inputs, { 0, index, 0 },
    { batch, 1, channels }, name .. "/slice", dtype), { batch, channels },
    name .. "/step", dtype)
end

local function forward_log_partition(graph, inputs, sequence_lengths,
    transition_params, shape, name, dtype)
  local batch, steps, channels = shape[1], shape[2], shape[3]
  local alpha = time_slice(graph, inputs, 0, batch, channels,
    name .. "/initial", dtype)
  for step = 1, steps - 1 do
    local current = time_slice(graph, inputs, step, batch, channels,
      name .. "/input_" .. step, dtype)
    local candidate = tf.add(graph, tf.expand_dims(graph, alpha, 2,
      name .. "/alpha_expanded_" .. step, dtype), tf.expand_dims(graph,
      transition_params, 0, name .. "/transition_expanded_" .. step, dtype),
      name .. "/candidate_" .. step, dtype)
    local next_alpha = tf.add(graph, tf.reduce_logsumexp(graph, candidate,
      { 1 }, name .. "/logsumexp_" .. step, dtype, false), current,
      name .. "/next_alpha_" .. step, dtype)
    local active = tf.greater(graph, tf.cast(graph, sequence_lengths,
      sequence_lengths.dtype or "int32", "int32", name .. "/lengths_cast_" ..
      step), tf.constant(graph, step, name .. "/step_" .. step, "int32"),
      name .. "/active_" .. step, "int32")
    active = tf.tile(graph, tf.expand_dims(graph, active, 1,
      name .. "/active_expanded_" .. step, "bool"), { 1, channels },
      name .. "/active_tiled_" .. step, "bool")
    alpha = tf.where(graph, active, next_alpha, alpha,
      name .. "/alpha_" .. step, dtype)
  end
  return tf.reduce_logsumexp(graph, alpha, { 1 }, name .. "/log_partition",
    dtype, false)
end

function Text.crf_log_norm(graph, inputs, sequence_lengths, transition_params,
    options)
  options = options or {}
  local name = options.name or "crf_log_norm"
  local dtype = options.dtype or inputs.dtype or "float32"
  local shape = input_shape(inputs, options, name)
  return forward_log_partition(graph, inputs, sequence_lengths,
    transition_params, shape, name, dtype)
end

function Text.crf_log_likelihood(graph, inputs, tag_indices, sequence_lengths,
    transition_params, options)
  options = options or {}
  local name = options.name or "crf_log_likelihood"
  local dtype = options.dtype or inputs.dtype or "float32"
  local shape = input_shape(inputs, options, name)
  local batch, steps = shape[1], shape[2]
  local score = Text.crf_sequence_score(graph, inputs, tag_indices,
    sequence_lengths, transition_params, { name = name .. "/score",
      dtype = dtype, input_shape = shape, tag_shape = { batch, steps } })
  local log_z = forward_log_partition(graph, inputs, sequence_lengths,
    transition_params, shape, name .. "/norm", dtype)
  return tf.sub(graph, score, log_z, name .. "/log_likelihood", dtype)
end

function Text.crf_decode(graph, inputs, transition_params, sequence_lengths,
    options)
  options = options or {}
  local name = options.name or "crf_decode"
  local dtype = options.dtype or inputs.dtype or "float32"
  local shape = input_shape(inputs, options, name)
  local batch, steps, channels = shape[1], shape[2], shape[3]
  local scores = time_slice(graph, inputs, 0, batch, channels,
    name .. "/initial", dtype)
  local pointers = {}
  for step = 1, steps - 1 do
    local current = time_slice(graph, inputs, step, batch, channels,
      name .. "/input_" .. step, dtype)
    local candidate = tf.add(graph, tf.expand_dims(graph, scores, 2,
      name .. "/scores_expanded_" .. step, dtype), tf.expand_dims(graph,
      transition_params, 0, name .. "/transition_expanded_" .. step, dtype),
      name .. "/candidate_" .. step, dtype)
    local best = tf.reduce_max(graph, candidate, { 1 },
      name .. "/best_" .. step, dtype, false)
    local pointer = tf.argmax(graph, candidate, 1,
      name .. "/pointer_" .. step, dtype, "int32")
    local next_scores = tf.add(graph, best, current,
      name .. "/next_scores_" .. step, dtype)
    local active = tf.greater(graph, tf.cast(graph, sequence_lengths,
      sequence_lengths.dtype or "int32", "int32", name .. "/lengths_cast_" ..
      step), tf.constant(graph, step, name .. "/step_" .. step, "int32"),
      name .. "/active_" .. step, "int32")
    active = tf.tile(graph, tf.expand_dims(graph, active, 1,
      name .. "/active_expanded_" .. step, "bool"), { 1, channels },
      name .. "/active_tiled_" .. step, "bool")
    scores = tf.where(graph, active, next_scores, scores,
      name .. "/scores_" .. step, dtype)
    pointers[step] = pointer
  end
  local best_score = tf.reduce_max(graph, scores, { 1 },
    name .. "/best_score", dtype, false)
  local current_tag = tf.argmax(graph, scores, 1, name .. "/last_tag", dtype,
    "int32")
  local batch_indices = tf.reshape(graph, tf.range(graph, 0, batch, 1,
    name .. "/batch_range", "int32"), { batch, 1 }, name .. "/batch_column",
    "int32")
  local tags = {}
  for step = steps, 1, -1 do
    tags[step] = current_tag
    if step > 1 then
      local indices = tf.concat(graph, { batch_indices,
        tf.reshape(graph, current_tag, { batch, 1 }, name .. "/tag_column_" ..
          step, "int32") }, 1, name .. "/backtrack_indices_" .. step, "int32")
      current_tag = tf.gather_nd(graph, pointers[step - 1], indices,
        name .. "/backtrack_" .. step, "int32", "int32")
    end
  end
  local decoded = tf.stack(graph, tags, 1, name .. "/decoded", "int32")
  local mask = time_mask(graph, sequence_lengths, batch, steps, name)
  decoded = tf.where(graph, mask, decoded, tf.constant(graph, 0,
    name .. "/zero", "int32"), name .. "/masked_decoded", "int32")
  return decoded, best_score
end

function Text.sequence_mask(graph, lengths, maxlen, options)
  options = options or {}
  local name = options.name or "sequence_mask"
  if type(maxlen) ~= "number" or maxlen % 1 ~= 0 or maxlen < 1 then
    error(name .. " maxlen must be a positive integer", 3)
  end
  local times = tf.range(graph, 0, maxlen, 1, name .. "/range", "int32")
  times = tf.reshape(graph, times, { 1, maxlen }, name .. "/times", "int32")
  local lengths_op = tf.reshape(graph, tf.cast(graph, lengths,
    lengths.dtype or "int32", "int32", name .. "/lengths_cast"), { -1, 1 },
    name .. "/lengths", "int32")
  return tf.less(graph, times, lengths_op, name .. "/mask", "int32")
end

function Text.reverse_sequence(graph, input, lengths, options)
  options = options or {}
  local name = options.name or "reverse_sequence"
  local dtype = options.dtype or input.dtype or "float32"
  local seq_dim = options.seq_dim or 1
  local batch_dim = options.batch_dim or 0
  return tf.reverse_sequence(graph, input, lengths, seq_dim, batch_dim, name,
    dtype, lengths.dtype or "int32")
end

function Text.pad_sequences(sequences, maxlen, options)
  options = options or {}
  local padding = options.padding or "post"
  local truncating = options.truncating or "post"
  local value = options.value or 0
  if type(sequences) ~= "table" or #sequences == 0 then
    error("pad_sequences requires a non-empty sequence list", 3)
  end
  if type(maxlen) ~= "number" or maxlen % 1 ~= 0 or maxlen < 1 then
    error("pad_sequences maxlen must be a positive integer", 3)
  end
  if padding ~= "post" and padding ~= "pre" then
    error("pad_sequences padding must be post or pre", 3)
  end
  if truncating ~= "post" and truncating ~= "pre" then
    error("pad_sequences truncating must be post or pre", 3)
  end
  local result = {}
  for index, sequence in ipairs(sequences) do
    if type(sequence) ~= "table" then
      error("pad_sequences entries must be tables", 3)
    end
    local values = {}
    if #sequence > maxlen and truncating == "post" then
      for position = 1, maxlen do values[position] = sequence[position] end
    elseif #sequence > maxlen then
      for position = #sequence - maxlen + 1, #sequence do
        values[#values + 1] = sequence[position]
      end
    else
      if padding == "pre" then
        for _ = 1, maxlen - #sequence do values[#values + 1] = value end
      end
      for position = 1, #sequence do values[#values + 1] = sequence[position] end
      if padding == "post" then
        for _ = 1, maxlen - #sequence do values[#values + 1] = value end
      end
    end
    result[index] = values
  end
  return result
end

function Text.crf_constrained_decode(graph, inputs, transition_params,
    allowed_transitions, sequence_lengths, options)
  options = options or {}
  local name = options.name or "crf_constrained_decode"
  local dtype = options.dtype or inputs.dtype or "float32"
  if type(allowed_transitions) ~= "table" or #allowed_transitions == 0 then
    error(name .. " requires a transition table", 3)
  end
  local allowed_values = {}
  for row_index, row in ipairs(allowed_transitions) do
    if type(row) ~= "table" or #row ~= #allowed_transitions then
      error(name .. " allowed transitions must be a square table", 3)
    end
    allowed_values[row_index] = {}
    for column_index, value in ipairs(row) do
      if value ~= true and value ~= false and value ~= 1 and value ~= 0 then
        error(name .. " allowed transitions must be boolean", 3)
      end
      allowed_values[row_index][column_index] = value and 1 or 0
    end
  end
  local allowed = tf.constant(graph, allowed_values, name .. "/allowed",
    dtype)
  local penalty = tf.mul(graph, tf.sub(graph, tf.constant(graph, 1,
    name .. "/one", dtype), allowed, name .. "/disallowed", dtype),
    tf.constant(graph, -1e9, name .. "/penalty", dtype),
    name .. "/penalty_values", dtype)
  local masked = tf.add(graph, transition_params, penalty,
    name .. "/masked_transition", dtype)
  return Text.crf_decode(graph, inputs, masked, sequence_lengths,
    { name = name, dtype = dtype, input_shape = options.input_shape })
end

function Text.ctc_greedy_decode(graph, inputs, sequence_length, options)
  options = options or {}
  local name = options.name or "ctc_greedy_decode"
  local desc = graph:new_operation("CTCGreedyDecoder", name)
  desc:add_input(inputs)
  desc:add_input(sequence_length)
  desc:set_bool("merge_repeated", options.merge_repeated ~= false)
  local result = desc:finish()
  return {
    indices = { oper = result.oper, index = 0, name = name .. ":0",
      dtype = "int64" },
    values = { oper = result.oper, index = 1, name = name .. ":1",
      dtype = "int64" },
    shape = { oper = result.oper, index = 2, name = name .. ":2",
      dtype = "int64" },
    log_probability = { oper = result.oper, index = 3, name = name .. ":3",
      dtype = "float32" },
  }
end

Text.CTCGreedyDecode = Text.ctc_greedy_decode

function Text.ctc_beam_search_decode(graph, inputs, sequence_length, options)
  options = options or {}
  local name = options.name or "ctc_beam_search_decode"
  local beam_width = options.beam_width or 100
  local top_paths = options.top_paths or 1
  local desc = graph:new_operation("CTCBeamSearchDecoder", name)
  desc:add_input(inputs)
  desc:add_input(sequence_length)
  desc:set_int("beam_width", beam_width)
  desc:set_int("top_paths", top_paths)
  desc:set_bool("merge_repeated", options.merge_repeated ~= false)
  local result = desc:finish()
  return {
    indices = { oper = result.oper, index = 0, name = name .. ":0",
      dtype = "int64" },
    values = { oper = result.oper, index = 1, name = name .. ":1",
      dtype = "int64" },
    shape = { oper = result.oper, index = 2, name = name .. ":2",
      dtype = "int64" },
    log_probability = { oper = result.oper, index = 3, name = name .. ":3",
      dtype = "float32" },
    beam_width = beam_width,
    top_paths = top_paths,
  }
end

Text.CTCBeamSearchDecode = Text.ctc_beam_search_decode

function Text.ctc_decode(graph, inputs, sequence_length, options)
  options = options or {}
  local method = options.method or "greedy"
  if method == "greedy" then
    return Text.ctc_greedy_decode(graph, inputs, sequence_length, options)
  elseif method == "beam" or method == "beam_search" then
    return Text.ctc_beam_search_decode(graph, inputs, sequence_length, options)
  end
  error((options.name or "ctc_decode") .. " unsupported method " ..
    tostring(method), 3)
end

Text.CTCDecode = Text.ctc_decode

return Text
