local root = (arg and arg[0] or "tests/run.lua"):match("^(.*)tests/run.lua$")
  or "."
local tf_root = os.getenv("TENSORFLOW_LUA_ROOT")
if not tf_root or not io.open(tf_root .. "/tensorflow/init.lua", "r") then
  tf_root = root .. "/../tensorflow-lua"
  if not io.open(tf_root .. "/tensorflow/init.lua", "r") then
    tf_root = root .. "/tensorflow-lua"
  end
end
package.path = root .. "/?.lua;" .. root .. "/?/init.lua;" ..
  tf_root .. "/?.lua;" .. tf_root .. "/?/init.lua;" .. package.path

local tf = require("tensorflow")
local tfa = require("tensorflow_addons")
local passed, failed = 0, 0
local failures = {}

local function test(name, fn)
  local ok, err = pcall(fn)
  if ok then
    passed = passed + 1
    io.write(".")
  else
    failed = failed + 1
    failures[#failures + 1] = name .. "\n  " .. tostring(err)
    io.write("F")
  end
  io.flush()
end

local function assert_eq(actual, expected, label)
  if actual ~= expected then
    error(string.format("%s: expected %s, got %s", label or "value",
      tostring(expected), tostring(actual)), 2)
  end
end

local function assert_true(value, label)
  if not value then error(label or "expected true", 2) end
end

local function near(actual, expected, tolerance, label)
  if math.abs(actual - expected) > (tolerance or 1e-5) then
    error(string.format("%s: expected %s, got %s", label or "value",
      tostring(expected), tostring(actual)), 2)
  end
end

local function run(graph, feeds, output)
  local session = tf.Session.new(graph)
  local value = session:run(feeds, { output })[1]:totable()
  session:close()
  return value
end

test("activation outputs are finite and shaped", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "x")
  local activations = {
    tfa.activations.gelu(graph, input, "gelu"),
    tfa.activations.swish(graph, input, "swish"),
    tfa.activations.mish(graph, input, "mish"),
    tfa.activations.lisht(graph, input, "lisht"),
    tfa.activations.tanhshrink(graph, input, "tanhshrink"),
  }
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { -1, 0, 1, 2 } }, activations)
  for index, tensor in ipairs(values) do
    assert_eq(#tensor:shape(), 1)
    for _, value in ipairs(tensor:totable()) do
      assert_true(value == value, "activation " .. index .. " produced NaN")
    end
  end
  near(values[2]:totable()[2], 0, 1e-6, "swish(0)")
  near(values[3]:totable()[2], 0, 1e-6, "mish(0)")
  session:close()
end)

test("focal loss matches the binary formula", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "predictions")
  local loss = tfa.losses.focal(graph, labels, predictions,
    { gamma = 2, alpha = 0.25 })
  local value = run(graph, { [labels] = { { 1, 0 }, { 1, 0 } },
    [predictions] = { { 0.9, 0.1 }, { 0.9, 0.1 } } }, loss)
  near(value,
    (-0.25 * 0.01 * math.log(0.9) - 0.75 * 0.01 * math.log(0.9)) / 2,
    1e-6, "focal")
end)

test("dice and tversky losses vanish for perfect overlap", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "predictions")
  local dice = tfa.losses.dice(graph, labels, predictions)
  local tversky = tfa.losses.tversky(graph, labels, predictions)
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 0 }, { 0, 1 } },
  }, { dice, tversky })
  near(values[1]:totable(), 0, 1e-6, "dice")
  near(values[2]:totable(), 0, 1e-6, "tversky")
  session:close()
end)

test("binary metrics are exact for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "labels")
  local predictions = tf.placeholder(graph, "float32", { 4 }, "predictions")
  local outputs = {
    tfa.metrics.f1_score(graph, predictions, labels),
    tfa.metrics.fbeta_score(graph, predictions, labels, { beta = 2 }),
    tfa.metrics.matthews_corrcoef(graph, predictions, labels),
    tfa.metrics.r_square(graph, predictions, labels),
    tfa.metrics.pearson_correlation(graph, predictions, labels),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 1, 0, 1, 0 },
    [predictions] = { 1, 0, 1, 0 },
  }, outputs)
  near(values[1]:totable(), 1, 1e-6, "f1")
  near(values[2]:totable(), 1, 1e-6, "fbeta")
  near(values[3]:totable(), 1, 1e-6, "matthews")
  near(values[4]:totable(), 1, 1e-6, "r2")
  near(values[5]:totable(), 1, 1e-6, "pearson")
  session:close()
end)

test("group normalization produces zero-mean groups", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 4 }, "x")
  local layer = tfa.layers.group_normalization(graph, input, 2,
    { input_shape = { 4 }, name = "groupnorm" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local output = session:run({ [input] = { { 1, 2, 3, 4 },
    { 2, 3, 4, 5 } } }, { layer.output })[1]:totable()
  near((output[1][1] + output[1][2] + output[2][1] + output[2][2]) / 4, 0,
    1e-5, "first group")
  near((output[1][3] + output[1][4] + output[2][3] + output[2][4]) / 4, 0,
    1e-5, "second group")
  session:close()
end)

test("layer and instance normalization preserve shapes", function()
  local graph = tf.Graph.new()
  local flat = tf.placeholder(graph, "float32", { 2, 4 }, "flat")
  local image = tf.placeholder(graph, "float32", { 1, 2, 2, 4 }, "image")
  local layer = tfa.layers.layer_normalization(graph, flat,
    { input_shape = { 4 }, name = "layernorm" })
  local instance = tfa.layers.instance_normalization(graph, image,
    { input_shape = { 2, 2, 4 }, name = "instancenorm" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  session:run({}, {}, instance.initializers)
  local flat_output = session:run({ [flat] = { { 1, 2, 3, 4 },
    { 2, 3, 4, 5 } } }, { layer.output })[1]
  local image_output = session:run({ [image] = { { { { 1, 2, 3, 4 },
    { 2, 3, 4, 5 } }, { { 3, 4, 5, 6 }, { 4, 5, 6, 7 } } } } },
    { instance.output })[1]
  assert_eq(table.concat(flat_output:shape(), ","), "2,4")
  assert_eq(table.concat(image_output:shape(), ","), "1,2,2,4")
  session:close()
end)

test("callbacks stop on non-finite values", function()
  local callback = tfa.callbacks.TerminateOnNaN()
  local history = { loss = { 1, 2, 0 / 0 } }
  callback.on_epoch_end(history)
  assert_eq(history.stop_training, true)
  assert_eq(callback.stopped_by, "loss")
end)

test("BackupAndRestore delegates to the model", function()
  local calls = {}
  local model = {
    load_training = function(_, path) calls.load = path; return true end,
    save_training = function(_, path) calls.save = path end,
  }
  local callback = tfa.callbacks.BackupAndRestore("/tmp/addons-backup")
  callback.on_train_begin({}, model)
  callback.on_epoch_end({}, 1, model)
  assert_eq(calls.load, "/tmp/addons-backup")
  assert_eq(calls.save, "/tmp/addons-backup")
  assert_eq(callback.restored, true)
  assert_eq(callback.saved, true)
end)

test("LAMB updates variables and optimizer state", function()
  math.randomseed(46)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 1 }, "input")
  local target = tf.placeholder(graph, "float32", { 2, 1 }, "target")
  local weight = require("tensorflow.train").variable(graph, { { 0.5 } },
    "weight", { dtype = "float32" })
  local output = tf.matmul(graph, input, weight.read, "output", "float32")
  local loss = tf.losses.mean_squared_error(graph, output, target,
    { axes = { 0, 1 } })
  local targets, _, state = tfa.optimizers.LAMB(graph, loss, { weight },
    { learning_rate = 0.01 })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({ [input] = { { 1 }, { 2 } }, [target] = { { 1 }, { 2 } } }, {},
    targets)
  local value = session:run({}, { weight.read })[1]:totable()[1][1]
  assert_true(value == value, "LAMB produced NaN")
  assert_true(value ~= 0.5, "LAMB did not update the weight")
  session:close()
end)


test("Cohen's kappa is one for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "labels")
  local predictions = tf.placeholder(graph, "float32", { 4 }, "predictions")
  local metric = tfa.metrics.cohen_kappa(graph, predictions, labels)
  local value = run(graph, { [labels] = { 1, 0, 1, 0 },
    [predictions] = { 1, 0, 1, 0 } }, metric)
  near(value, 1, 1e-6, "kappa")
end)

test("CSVLogger writes a header and epochs", function()
  local path = "/tmp/tfa-csv-logger.csv"
  os.remove(path)
  local callback = tfa.callbacks.CSVLogger(path)
  callback.on_train_begin({ loss = {} })
  callback.on_epoch_end({ loss = { 1.5 } })
  callback.on_epoch_end({ loss = { 0.5 } })
  local file = assert(io.open(path, "r"))
  local content = file:read("*a")
  file:close()
  os.remove(path)
  assert_true(content:find("loss", 1, true) ~= nil)
  assert_true(content:find("1.5", 1, true) ~= nil)
  assert_true(content:find("0.5", 1, true) ~= nil)
end)

test("NovoGrad updates variables and optimizer state", function()
  math.randomseed(47)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 1 }, "ng_input")
  local target = tf.placeholder(graph, "float32", { 2, 1 }, "ng_target")
  local weight = require("tensorflow.train").variable(graph, { { 0.5 } },
    "ng_weight", { dtype = "float32" })
  local output = tf.matmul(graph, input, weight.read, "ng_output",
    "float32")
  local loss = tf.losses.mean_squared_error(graph, output, target,
    { axes = { 0, 1 } })
  local targets, _, state = tfa.optimizers.NovoGrad(graph, loss, { weight },
    { learning_rate = 0.01 })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({ [input] = { { 1 }, { 2 } }, [target] = { { 1 }, { 2 } } }, {},
    targets)
  local value = session:run({}, { weight.read })[1]:totable()[1][1]
  assert_true(value == value, "NovoGrad produced NaN")
  assert_true(value ~= 0.5, "NovoGrad did not update the weight")
  session:close()
end)


test("Lookahead rejects invalid sync periods", function()
  for _, period in ipairs({ 0, -2, 1.5, "5" }) do
    local ok, err = pcall(tfa.optimizers.Lookahead, tfa.optimizers.LAMB,
      { sync_period = period })
    assert_true(not ok, "Lookahead should reject period " .. tostring(period))
    assert_true(tostring(err):find("sync_period", 1, true) ~= nil,
      "invalid period error should mention sync_period")
  end
end)

test("Lookahead leaves slow weights alone until the sync step", function()
  local graph = tf.Graph.new()
  local weight = require("tensorflow.train").variable(graph, { { 1.0 } },
    "la_weight", { dtype = "float32" })
  local function base(g, _, variables)
    local variable = variables[1]
    local delta = tf.constant(g, { { 0.1 } }, "la_base/delta", "float32")
    local next_weight = tf.sub(g, variable.read, delta, "la_base/next",
      "float32")
    local desc = g:new_operation("Assign", "la_base/assign")
    desc:add_input(variable.ref)
    desc:add_input(next_weight)
    desc:set_type("T", "float32")
    desc:set_bool("use_locking", true)
    return { desc:finish() }
  end
  local optimizer = tfa.optimizers.Lookahead(base,
    { sync_period = 3, slow_step_size = 0.5 })
  local targets, gradients, state = optimizer(graph, nil, { weight })
  assert_eq(#gradients, 0)
  local slow = state.slow_weights[1]
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  local function read(variable) return session:run({}, { variable.read })[1]
    :totable()[1][1] end

  local desc = graph:new_operation("Assign", "la_set_slow")
  desc:add_input(slow.ref)
  desc:add_input(tf.constant(graph, { { 10.0 } }, "la_set_slow/value",
    "float32"))
  desc:set_type("T", "float32")
  desc:set_bool("use_locking", true)
  session:run({}, {}, { desc:finish() })
  assert_eq(read(slow), 10)

  session:run({}, {}, targets)
  near(read(weight), 0.9, 1e-6, "fast weight after first step")
  assert_eq(read(slow), 10)
  session:run({}, {}, targets)
  near(read(weight), 0.8, 1e-6, "fast weight after second step")
  assert_eq(read(slow), 10)

  local before_sync = read(weight)
  session:run({}, {}, targets)
  local fast = read(weight)
  local synced = read(slow)
  near(fast, synced, 1e-6, "fast and slow weights after sync")
  near(synced, 5.35, 1e-5, "blended slow weight")
  assert_true(fast > before_sync, "fast weight should move toward slow")
  assert_true(synced < 10, "slow weight should move toward fast")
  near(session:run({}, { state.step.read })[1]:totable(), 3, 0, "step")
  session:close()
end)

test("Lookahead defaults initialize slow weights from fast weights", function()
  local graph = tf.Graph.new()
  local weight = require("tensorflow.train").variable(graph, { { 3.0 } },
    "la_default_weight", { dtype = "float32" })
  local function base(g, _, variables)
    local variable = variables[1]
    local delta = tf.constant(g, { { 0.1 } }, "la_default/delta", "float32")
    local next_weight = tf.sub(g, variable.read, delta, "la_default/next",
      "float32")
    local desc = g:new_operation("Assign", "la_default/assign")
    desc:add_input(variable.ref)
    desc:add_input(next_weight)
    desc:set_type("T", "float32")
    desc:set_bool("use_locking", true)
    return { desc:finish() }
  end
  local optimizer = tfa.optimizers.Lookahead(base)
  local targets, _, state = optimizer(graph, nil, { weight })
  assert_eq(state.sync_period, 5)
  assert_eq(state.slow_step_size, 0.5)
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(state.initializers) })
  local function read(variable) return session:run({}, { variable.read })[1]
    :totable()[1][1] end
  near(read(weight), 3, 1e-6, "initialized fast weight")
  near(read(state.slow_weights[1]), 3, 1e-6, "initialized slow weight")
  session:run({}, {}, targets)
  near(read(weight), 2.9, 1e-6, "fast weight after non-sync step")
  near(read(state.slow_weights[1]), 3, 1e-6, "slow weight before sync")
  session:close()
end)

test("Lookahead wraps LAMB and synchronizes after the period", function()
  math.randomseed(48)
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 1 }, "la_input")
  local target = tf.placeholder(graph, "float32", { 2, 1 }, "la_target")
  local weight = require("tensorflow.train").variable(graph, { { 2.0 } },
    "la_lamb_weight", { dtype = "float32" })
  local output = tf.matmul(graph, input, weight.read, "la_output", "float32")
  local loss = tf.losses.mean_squared_error(graph, output, target,
    { axes = { 0, 1 } })
  local optimizer = tfa.optimizers.Lookahead(tfa.optimizers.LAMB,
    { sync_period = 2, slow_step_size = 0.5, learning_rate = 0.05 })
  local targets, _, state = optimizer(graph, loss, { weight })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  local function read(variable) return session:run({}, { variable.read })[1]
    :totable()[1][1] end
  local feeds = { [input] = { { 1 }, { 2 } }, [target] = { { 1 }, { 2 } } }
  session:run(feeds, {}, targets)
  near(read(state.slow_weights[1]), 2, 1e-6, "slow weight after first step")
  assert_true(read(weight) ~= 2, "LAMB did not update the fast weight")
  session:run(feeds, {}, targets)
  near(read(weight), read(state.slow_weights[1]), 1e-6,
    "LAMB fast and slow weights after sync")
  session:close()
end)

test("triplet loss uses the configured margin", function()
  local graph = tf.Graph.new()
  local anchor = tf.placeholder(graph, "float32", { 1 }, "anchor")
  local positive = tf.placeholder(graph, "float32", { 1 }, "positive")
  local negative = tf.placeholder(graph, "float32", { 1 }, "negative")
  local loss = tfa.losses.triplet(graph, anchor, positive, negative,
    { margin = 1 })
  local session = tf.Session.new(graph)
  local zero = session:run({ [anchor] = { 0 }, [positive] = { 0 },
    [negative] = { 1 } }, { loss })[1]:totable()
  local one = session:run({ [anchor] = { 0 }, [positive] = { 1 },
    [negative] = { 1 } }, { loss })[1]:totable()
  near(zero, 0, 1e-6, "triplet zero")
  near(one, 1, 1e-6, "triplet margin")
  session:close()
end)

test("weight normalization has unit column norms", function()
  math.randomseed(49)
  local graph = tf.Graph.new()
  local layer = tfa.layers.weight_normalization(graph, { 3, 2 },
    { name = "wn" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]:totable()
  for column = 1, 2 do
    local total = 0
    for row = 1, 3 do total = total + values[row][column] ^ 2 end
    near(total, 1, 1e-5, "column " .. column)
  end
  session:close()
end)


test("contrastive loss grows with labeled distances", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "labels")
  local left = tf.placeholder(graph, "float32", { 2, 2 }, "left")
  local right = tf.placeholder(graph, "float32", { 2, 2 }, "right")
  local loss = tfa.losses.contrastive(graph, labels, left, right,
    { margin = 1 })
  local session = tf.Session.new(graph)
  local close = session:run({ [labels] = { 1, 0 }, [left] = { { 0, 0 }, { 0, 0 } },
    [right] = { { 0, 0 }, { 2, 0 } } }, { loss })[1]:totable()
  local far = session:run({ [labels] = { 1, 0 }, [left] = { { 0, 0 }, { 0, 0 } },
    [right] = { { 2, 0 }, { 2, 0 } } }, { loss })[1]:totable()
  assert_true(far > close, "contrastive loss should increase")
  session:close()
end)

test("giou loss matches analytic values for paired boxes", function()
  local cases = {
    { key = "identical", truth = { 0, 0, 2, 2 },
      predicted = { 0, 0, 2, 2 }, expected = 0 },
    { key = "disjoint", truth = { 0, 0, 2, 2 },
      predicted = { 3, 0, 5, 2 }, expected = 6 / 5 },
    { key = "partial", truth = { 0, 0, 2, 2 },
      predicted = { 1, 1, 3, 3 }, expected = 68 / 63 },
    { key = "nested", truth = { 0, 0, 4, 4 },
      predicted = { 1, 1, 3, 3 }, expected = 3 / 4 },
  }
  for _, case in ipairs(cases) do
    local graph = tf.Graph.new()
    local labels = tf.placeholder(graph, "float32", { 1, 4 },
      case.key .. "_labels")
    local predictions = tf.placeholder(graph, "float32", { 1, 4 },
      case.key .. "_predictions")
    local loss = tfa.losses.giou(graph, labels, predictions)
    local value = run(graph, { [labels] = { case.truth },
      [predictions] = { case.predicted } }, loss)
    near(value, case.expected, 1e-6, "giou " .. case.key)
  end
end)

test("giou loss averages one-vs-one batch pairs", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "giou_batch_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 4 },
    "giou_batch_predictions")
  local loss = tfa.losses.giou(graph, labels, predictions)
  local value = run(graph, {
    [labels] = { { 0, 0, 2, 2 }, { 0, 0, 4, 4 } },
    [predictions] = { { 0, 0, 2, 2 }, { 1, 1, 3, 3 } },
  }, loss)
  near(value, 3 / 8, 1e-6, "giou batch mean")
end)

test("giou loss is finite for degenerate boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 },
    "giou_degenerate_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 4 },
    "giou_degenerate_predictions")
  local loss = tfa.losses.giou(graph, labels, predictions)
  local value = run(graph, {
    [labels] = { { 0, 0, 0, 0 }, { 1, 1, 1, 1 } },
    [predictions] = { { 0, 0, 0, 0 }, { 2, 2, 2, 2 } },
  }, loss)
  assert_true(value == value, "giou degenerate boxes produced NaN")
  assert_true(value >= 0, "giou degenerate boxes produced a negative loss")
end)

test("spectral normalization has a finite norm and updates state", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 2, 0 }, { 0, 1 } }, "spectral_weight",
    { dtype = "float32" })
  local layer = tfa.layers.spectral_normalization(graph, weight.read,
    { weight_shape = { 2, 2 }, iterations = 3, name = "spectral" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(layer.initializers) })
  local values = session:run({}, { layer.output })[1]:totable()
  local largest = 0
  for row = 1, 2 do
    for column = 1, 2 do
      largest = math.max(largest, math.abs(values[row][column]))
    end
  end
  assert_true(largest <= 1.01, "spectral weight should have norm <= 1")
  session:run({}, {}, layer.updates)
  local u = session:run({}, { layer.u.read })[1]:totable()
  assert_true(u[1][1] == u[1][1], "u must remain finite")
  session:close()
end)

test("multiclass_f1 reports macro F1", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 3, 3 }, "mcp")
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "mcl")
  local metric = tfa.metrics.multiclass_f1(graph, predictions, labels, 3)
  local session = tf.Session.new(graph)
  local value = session:run({
    [predictions] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 1, 0, 0 } },
  }, { metric })[1]:totable()
  assert_true(value > 0.6 and value < 0.9)
  session:close()
end)

test("multiclass f1 is one for perfect predictions", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "int32", { 4 }, "mf1_pred")
  local labels = tf.placeholder(graph, "float32", { 4, 3 }, "mf1_labels")
  local outputs = {
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "macro", num_classes = 3, name = "mf1_macro" }),
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "micro", num_classes = 3, name = "mf1_micro" }),
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "weighted", num_classes = 3, name = "mf1_weighted" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0, 1, 2, 0 },
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, { 1, 0, 0 } },
  }, outputs)
  for index = 1, 3 do
    near(values[index]:totable(), 1, 1e-6, "perfect f1 " .. index)
  end
  session:close()
end)

test("multiclass f1 distinguishes macro, micro, and weighted averages",
    function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "int32", { 5 }, "mf1_avg_pred")
  local labels = tf.placeholder(graph, "float32", { 5, 3 }, "mf1_avg_labels")
  local outputs = {
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "macro", name = "mf1_avg_macro" }),
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "micro", name = "mf1_avg_micro" }),
    tfa.metrics.f1_score(graph, predictions, labels,
      { average = "weighted", name = "mf1_avg_weighted" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0, 0, 1, 2, 2 },
    [labels] = { { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 },
      { 0, 0, 1 } },
  }, outputs)
  near(values[1]:totable(), 22 / 45, 1e-6, "macro f1")
  near(values[2]:totable(), 3 / 5, 1e-6, "micro f1")
  near(values[3]:totable(), 46 / 75, 1e-6, "weighted f1")
  session:close()
end)

test("multiclass f1 accepts one-hot predictions and class labels", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 5, 3 },
    "mf1_hot_pred")
  local labels = tf.placeholder(graph, "int32", { 5 }, "mf1_class_labels")
  local metric = tfa.metrics.f1_score(graph, predictions, labels,
    { average = "weighted", num_classes = 3 })
  local values = run(graph, {
    [predictions] = { { 1, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 },
      { 0, 0, 1 }, { 0, 0, 1 } },
    [labels] = { 0, 0, 0, 1, 2 },
  }, metric)
  near(values, 46 / 75, 1e-6, "weighted one-hot f1")
end)

test("Cohen's kappa supports weighted multiclass confusion matrices",
    function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 3, 3 }, "ck_matrix")
  local predictions = tf.placeholder(graph, "int32", { 5 }, "ck_pred")
  local labels = tf.placeholder(graph, "int32", { 5 }, "ck_labels")
  local outputs = {
    tfa.metrics.cohen_kappa(graph, matrix,
      { weights = "none", name = "ck_none" }),
    tfa.metrics.cohen_kappa(graph, matrix,
      { weights = "linear", name = "ck_linear" }),
    tfa.metrics.cohen_kappa(graph, matrix,
      { weights = "quadratic", name = "ck_quadratic" }),
    tfa.metrics.cohen_kappa(graph, predictions, labels,
      { weights = "quadratic", name = "ck_from_classes" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [matrix] = { { 2, 1, 0 }, { 0, 0, 1 }, { 0, 0, 1 } },
    [predictions] = { 0, 0, 1, 2, 2 },
    [labels] = { 0, 0, 0, 1, 2 },
  }, outputs)
  near(values[1]:totable(), 3 / 8, 1e-6, "unweighted kappa")
  near(values[2]:totable(), 7 / 12, 1e-6, "linear kappa")
  near(values[3]:totable(), 3 / 4, 1e-6, "quadratic kappa")
  near(values[4]:totable(), 3 / 4, 1e-6, "kappa from class labels")
  session:close()
end)

test("multiclass metrics reject invalid options and shapes", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "inv_pred")
  local labels = tf.placeholder(graph, "float32", { 2 }, "inv_labels")
  local invalid_average = pcall(tfa.metrics.f1_score, graph, predictions,
    labels, { average = "median" })
  assert_true(not invalid_average, "invalid f1 average should fail")
  local invalid_classes = pcall(tfa.metrics.f1_score, graph, predictions,
    labels, { average = "macro", num_classes = 1 })
  assert_true(not invalid_classes, "invalid num_classes should fail")
  local invalid_weights = pcall(tfa.metrics.cohen_kappa, graph, predictions,
    labels, { weights = "cubic" })
  assert_true(not invalid_weights, "invalid kappa weights should fail")

  local mismatched = pcall(function()
    local bad_graph = tf.Graph.new()
    local bad_predictions = tf.placeholder(bad_graph, "int32", { 3 },
      "bad_pred")
    local bad_labels = tf.placeholder(bad_graph, "float32", { 2, 3 },
      "bad_labels")
    local bad_metric = tfa.metrics.f1_score(bad_graph, bad_predictions,
      bad_labels, { average = "macro", num_classes = 3 })
    local session = tf.Session.new(bad_graph)
    session:run({ [bad_predictions] = { 0, 1, 2 },
      [bad_labels] = { { 1, 0, 0 }, { 0, 1, 0 } } }, { bad_metric })
    session:close()
  end)
  assert_true(not mismatched, "mismatched prediction and label shapes fail")

  local nonsquare = pcall(function()
    local matrix_graph = tf.Graph.new()
    local matrix = tf.placeholder(matrix_graph, "float32", { 2, 3 },
      "bad_matrix")
    local bad_kappa = tfa.metrics.cohen_kappa(matrix_graph, matrix,
      { weights = "quadratic" })
    local session = tf.Session.new(matrix_graph)
    session:run({ [matrix] = { { 1, 0, 0 }, { 0, 1, 0 } } }, { bad_kappa })
    session:close()
  end)
  assert_true(not nonsquare, "non-square confusion matrix should fail")
end)

test("image flips and brightness adjust preserve shape", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 3, 1 }, "img")
  local left = tfa.image.flip_left_right(graph, input, "flip_lr")
  local up = tfa.image.flip_up_down(graph, input, "flip_ud")
  local bright = tfa.image.adjust_brightness(graph, input, 0.5, "bright")
  local session = tf.Session.new(graph)
  local output = session:run({ [input] = { { { { 1 }, { 2 }, { 3 } }, { { 4 }, { 5 }, { 6 } } } } },
    { left, up, bright })[1]
  assert_eq(table.concat(output:shape(), ","), "1,2,3,1")
  session:close()
end)

test("weight decay wrapper and quantization layer build graphs", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "qin")
  local quant = tfa.layers.quantization(graph, input, { name = "q" })
  local weight = tf.variable(graph, { { 1, 1 }, { 1, 1 } }, "w")
  local loss = tf.reduce_sum(graph, tf.mul(graph, quant, weight.read,
    "weighted", "float32"), { 0, 1 }, "qloss", "float32")
  local optimizer = tfa.optimizers.WeightDecay("adam", { weight_decay = 0.01 })
  local updates = optimizer(graph, loss, { weight })
  assert_true(#updates > 0)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local output = session:run({ [input] = { { 1, 2 }, { 3, 4 } } }, { quant })[1]
  assert_eq(table.concat(output:shape(), ","), "2,2")
  session:close()
end)

test("LazyAdam only updates elements with non-zero gradients", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1, 2 }, { 3, 4 } }, "lazy_weight",
    { dtype = "float32" })
  local mask = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "lazy_mask",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, mask,
    "lazy_weighted", "float32"), { 0, 1 }, "lazy_loss", "float32")
  local targets, gradients, state = tfa.optimizers.LazyAdam(graph, loss,
    { weight }, { learning_rate = 0.1 })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  session:run({}, {}, targets)
  local values = session:run({}, { weight.read })[1]:totable()
  near(values[1][1], 0.8, 1e-6, "lazy weight (1,1)")
  near(values[1][2], 2, 1e-6, "lazy untouched (1,2)")
  near(values[2][1], 3, 1e-6, "lazy untouched (2,1)")
  near(values[2][2], 3.8, 1e-6, "lazy weight (2,2)")
  local moments = session:run({}, { state.variables[3].read })[1]:totable()
  near(moments[1][1], 0.19, 1e-6, "lazy first moment")
  near(moments[1][2], 0, 1e-6, "lazy untouched moment")
  local beta1_power = session:run({}, { state.beta1_power.read })[1]:totable()
  near(beta1_power, 0.729, 1e-6, "lazy beta1 power")
  session:close()
end)

test("LazyAdam rejects an empty variable list", function()
  local ok, err = pcall(tfa.optimizers.LazyAdam, tf.Graph.new(), nil, {})
  assert_true(not ok, "LazyAdam should reject an empty variable list")
  assert_true(tostring(err):find("non-empty", 1, true) ~= nil,
    "LazyAdam error should mention a non-empty variable list")
end)

test("log_cosh matches the stable formula and reductions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "lc_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 }, "lc_pred")
  local elementwise = tfa.losses.log_cosh(graph, labels, predictions,
    { reduction = "none", name = "lc_none" })
  local mean = tfa.losses.log_cosh(graph, labels, predictions,
    { reduction = "mean", name = "lc_mean" })
  local total = tfa.losses.log_cosh(graph, labels, predictions,
    { reduction = "sum", name = "lc_sum" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0 },
    [predictions] = { 1, 1000 },
  }, { elementwise, mean, total })
  local single = math.log(math.cosh(1))
  local large = 1000 - math.log(2)
  local elements = values[1]:totable()
  near(elements[1], single, 1e-6, "log_cosh small residual")
  near(elements[2], large, 1e-3, "log_cosh large residual")
  near(values[2]:totable(), (single + large) / 2, 1e-3, "log_cosh mean")
  near(values[3]:totable(), single + large, 1e-3, "log_cosh sum")
  session:close()
end)

test("log_cosh rejects an unknown reduction", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 1 }, "lc_bad_labels")
  local predictions = tf.placeholder(graph, "float32", { 1 }, "lc_bad_pred")
  local ok = pcall(tfa.losses.log_cosh, graph, labels, predictions,
    { reduction = "median" })
  assert_true(not ok, "log_cosh should reject an unknown reduction")
end)

test("mean_iou averages IoU over classes present in the batch", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "int32", { 4 }, "miou_pred")
  local labels = tf.placeholder(graph, "int32", { 4 }, "miou_labels")
  local metric = tfa.metrics.mean_iou(graph, predictions, labels, 4,
    { name = "miou" })
  local session = tf.Session.new(graph)
  local value = session:run({
    [predictions] = { 0, 1, 2, 2 },
    [labels] = { 0, 1, 2, 0 },
  }, { metric })[1]:totable()
  near(value, 2 / 3, 1e-6, "mean_iou")
  session:close()
end)

test("mean_iou accepts one-hot rows and exposes the MeanIoU alias", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 3, 3 }, "miou_hot")
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "miou_hot_labels")
  local metric = tfa.metrics.MeanIoU(graph, predictions, labels,
    { num_classes = 3, name = "miou_hot_metric" })
  local value = run(graph, {
    [predictions] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
  }, metric)
  near(value, 1, 1e-6, "one-hot mean_iou")
end)

test("gaussian_filter2d preserves mass and smooths an impulse", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 }, "gauss_in")
  local filtered = tfa.image.gaussian_filter2d(graph, input,
    { filter_shape = { 3, 3 }, sigma = 1, padding = "CONSTANT",
      constant_values = 0, name = "gauss" })
  local session = tf.Session.new(graph)
  local tensor = session:run({ [input] = { {
    { { 0 }, { 0 }, { 0 } },
    { { 0 }, { 1 }, { 0 } },
    { { 0 }, { 0 }, { 0 } },
  } } }, { filtered })[1]
  assert_eq(table.concat(tensor:shape(), ","), "1,3,3,1")
  local values = tensor:totable()
  local expected_center = 1 / (1 + 4 * math.exp(-0.5) + 4 * math.exp(-1))
  near(values[1][2][2][1], expected_center, 1e-6, "gaussian center")
  local total = 0
  for _, row in ipairs(values[1]) do
    for _, pixel in ipairs(row) do total = total + pixel[1] end
  end
  near(total, 1, 1e-5, "gaussian mass")
  session:close()
end)

test("gaussian_filter2d supports rank-3 images with reflect padding",
    function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3, 3, 2 }, "gauss_hwc")
  local filtered = tfa.image.gaussian_filter2d(graph, input,
    { rank = 3, filter_shape = { 3, 3 }, sigma = 1, name = "gauss_hwc_out" })
  local session = tf.Session.new(graph)
  local tensor = session:run({ [input] = {
    { { 1, 1 }, { 1, 1 }, { 1, 1 } },
    { { 1, 1 }, { 1, 1 }, { 1, 1 } },
    { { 1, 1 }, { 1, 1 }, { 1, 1 } },
  } }, { filtered })[1]
  assert_eq(table.concat(tensor:shape(), ","), "3,3,2")
  local values = tensor:totable()
  for row = 1, 3 do
    for column = 1, 3 do
      for channel = 1, 2 do
        near(values[row][column][channel], 1, 1e-6, "gaussian constant image")
      end
    end
  end
  session:close()
end)

test("maxout selects the maximum of each channel group", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 4 }, "maxout_in")
  local output = tfa.layers.maxout(graph, input, 2, { name = "maxout" })
  local session = tf.Session.new(graph)
  local tensor = session:run({ [input] = { {
    { 1, 2, 3, 4 },
    { 5, 6, 7, 8 },
  } } }, { output })[1]
  assert_eq(table.concat(tensor:shape(), ","), "1,2,2")
  local values = tensor:totable()
  near(values[1][1][1], 2, 0, "maxout (1,1)")
  near(values[1][1][2], 4, 0, "maxout (1,2)")
  near(values[1][2][1], 6, 0, "maxout (2,1)")
  near(values[1][2][2], 8, 0, "maxout (2,2)")
  session:close()
end)

test("maxout supports a non-last axis and rejects indivisible groups",
    function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 4, 2 }, "maxout_axis_in")
  local output = tfa.layers.Maxout(graph, input, 2,
    { axis = 1, input_shape = { 2, 4, 2 }, name = "maxout_axis" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = {
    { { 1, 10 }, { 2, 20 }, { 3, 30 }, { 4, 40 } },
    { { 5, 50 }, { 6, 60 }, { 7, 70 }, { 8, 80 } },
  } }, { output })[1]:totable()
  near(values[1][1][1], 2, 0, "maxout axis batch0 group0 channel0")
  near(values[1][1][2], 20, 0, "maxout axis batch0 group0 channel1")
  near(values[1][2][1], 4, 0, "maxout axis batch0 group1 channel0")
  near(values[1][2][2], 40, 0, "maxout axis batch0 group1 channel1")
  near(values[2][1][1], 6, 0, "maxout axis batch1 group0 channel0")
  near(values[2][2][2], 80, 0, "maxout axis batch1 group1 channel1")
  local ok = pcall(tfa.layers.maxout, graph, input, 3,
    { axis = 0, input_shape = { 2, 4, 2 } })
  assert_true(not ok, "maxout should reject indivisible axis sizes")
  session:close()
end)

test("poisson returns the rate and applies inverse-CDF noise", function()
  local graph = tf.Graph.new()
  local log_rate = tf.placeholder(graph, "float32", { 2 }, "poisson_rate_in")
  local noise = tf.placeholder(graph, "float32", { 2 }, "poisson_noise_in")
  local deterministic = tfa.layers.poisson(graph, log_rate,
    { name = "poisson_rate" })
  local sampled = tfa.layers.poisson(graph, log_rate,
    { noise = noise, name = "poisson_sample" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [log_rate] = { 0, math.log(2) },
    [noise] = { 0.5, 0.5 },
  }, { deterministic, sampled })
  near(values[1]:totable()[1], 1, 1e-6, "poisson rate zero")
  near(values[1]:totable()[2], 2, 1e-6, "poisson rate log two")
  near(values[2]:totable()[1], -math.log(0.5), 1e-6, "poisson noise")
  near(values[2]:totable()[2], -math.log(0.5), 1e-6, "poisson noise")
  session:close()
end)

test("pinball loss matches the quantile formula and reductions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "pinball_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "pinball_predictions")
  local outputs = {
    tfa.losses.pinball(graph, labels, predictions,
      { tau = 0.1, reduction = "none", name = "pinball_none" }),
    tfa.losses.pinball(graph, labels, predictions,
      { tau = 0.1, reduction = "mean", name = "pinball_mean" }),
    tfa.losses.pinball(graph, labels, predictions,
      { tau = 0.1, reduction = "sum", name = "pinball_sum" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0, 1, 1 },
    [predictions] = { 1, 1, 1, 0 },
  }, outputs)
  local elementwise = values[1]:totable()
  local expected = { 0.9, 0.9, 0, 0.1 }
  for index = 1, 4 do
    near(elementwise[index], expected[index], 1e-6,
      "pinball element " .. index)
  end
  near(values[2]:totable(), 0.475, 1e-6, "pinball mean")
  near(values[3]:totable(), 1.9, 1e-6, "pinball sum")
  assert_true(tfa.losses.PinballLoss == tfa.losses.pinball)
  assert_true(tfa.losses.pinball_loss == tfa.losses.pinball)
  session:close()
end)

test("sigmoid focal cross entropy matches Addons values and logits", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3, 1 },
    "sigmoid_focal_labels")
  local predictions = tf.placeholder(graph, "float32", { 3, 1 },
    "sigmoid_focal_predictions")
  local elementwise = tfa.losses.sigmoid_focal_crossentropy(graph, labels,
    predictions, { reduction = "none", name = "sigmoid_focal_none" })
  local mean = tfa.losses.sigmoid_focal_crossentropy(graph, labels,
    predictions, { reduction = "mean", name = "sigmoid_focal_mean" })
  local total = tfa.losses.sigmoid_focal_crossentropy(graph, labels,
    predictions, { reduction = "sum", name = "sigmoid_focal_sum" })
  local logits = tf.constant(graph, { { 3.4760986898352724 },
    { 2.313634929180631 }, { -3.4760986898352733 } }, "sigmoid_focal_logits",
    "float32")
  local from_logits = tfa.losses.sigmoid_focal_crossentropy(graph, labels,
    logits, { from_logits = true, reduction = "none",
      name = "sigmoid_focal_logits" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { { 1 }, { 1 }, { 0 } },
    [predictions] = { { 0.97 }, { 0.91 }, { 0.03 } },
  }, { elementwise, mean, total, from_logits })
  local expected = { 6.853321684059441e-06, 1.909791259292635e-04,
    2.0559965052178325e-05 }
  local actual = values[1]:totable()
  for index = 1, 3 do
    near(actual[index][1], expected[index], 1e-8,
      "sigmoid focal element " .. index)
    near(values[4]:totable()[index][1], expected[index], 1e-6,
      "sigmoid focal logits element " .. index)
  end
  near(values[2]:totable(),
    (expected[1] + expected[2] + expected[3]) / 3, 1e-8, "sigmoid focal mean")
  near(values[3]:totable(), expected[1] + expected[2] + expected[3], 1e-8,
    "sigmoid focal sum")
  session:close()
end)

test("multilabel confusion matrix matches the Addons layout", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 3 },
    "mlcm_predictions")
  local labels = tf.placeholder(graph, "float32", { 2, 3 }, "mlcm_labels")
  local logits = tf.constant(graph, { { 100, -100, -100 },
    { -100, 100, 100 } }, "mlcm_logits", "float32")
  local metric = tfa.metrics.multilabel_confusion_matrix(graph, predictions,
    labels, 3, { name = "mlcm" })
  local alias = tfa.metrics.MultiLabelConfusionMatrix(graph, predictions,
    labels, { num_classes = 3, name = "mlcm_alias" })
  local thresholded = tfa.metrics.multilabel_confusion_matrix(graph,
    predictions, labels, 3, { threshold = 0.5, name = "mlcm_thresholded" })
  local from_logits = tfa.metrics.multilabel_confusion_matrix(graph, logits,
    labels, 3, { from_logits = true, threshold = 0.5,
      name = "mlcm_from_logits" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { { 1, 0, 1 }, { 0, 1, 0 } },
    [predictions] = { { 1, 0, 0 }, { 0, 1, 1 } },
  }, { metric, alias, thresholded, from_logits })
  local expected = {
    { { 1, 0 }, { 0, 1 } },
    { { 1, 0 }, { 0, 1 } },
    { { 0, 1 }, { 1, 0 } },
  }
  for class = 1, 3 do
    for row = 1, 2 do
      for column = 1, 2 do
        near(values[1]:totable()[class][row][column],
          expected[class][row][column], 0,
          string.format("mlcm class %d cell %d,%d", class, row, column))
        near(values[2]:totable()[class][row][column],
          expected[class][row][column], 0,
          string.format("mlcm alias class %d cell %d,%d", class, row, column))
        near(values[3]:totable()[class][row][column],
          expected[class][row][column], 0,
          string.format("mlcm threshold class %d cell %d,%d", class, row,
            column))
        near(values[4]:totable()[class][row][column],
          expected[class][row][column], 0,
          string.format("mlcm logits class %d cell %d,%d", class, row, column))
      end
    end
  end
  assert_true(tfa.metrics.MultiLabelConfusionMatrix ==
    tfa.metrics.multilabel_confusion_matrix)
  session:close()
end)

test("median_filter2d removes impulses and supports even filters", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 }, "median_in")
  local impulse = tfa.image.median_filter2d(graph, input,
    { filter_shape = { 3, 3 }, padding = "REFLECT", name = "median_impulse" })
  local ramp = tfa.image.median_filter2d(graph, input,
    { filter_shape = { 2, 2 }, padding = "CONSTANT", constant_values = 0,
      name = "median_ramp" })
  local session = tf.Session.new(graph)
  local impulse_tensor = session:run({ [input] = { {
    { { 0 }, { 0 }, { 0 } },
    { { 0 }, { 1 }, { 0 } },
    { { 0 }, { 0 }, { 0 } },
  } } }, { impulse })[1]
  assert_eq(table.concat(impulse_tensor:shape(), ","), "1,3,3,1")
  local impulse_values = impulse_tensor:totable()
  for row = 1, 3 do
    for column = 1, 3 do
      near(impulse_values[1][row][column][1], 0, 0,
        "median impulse removal")
    end
  end
  local ramp_tensor = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 } },
    { { 4 }, { 5 }, { 6 } },
    { { 7 }, { 8 }, { 9 } },
  } } }, { ramp })[1]
  local ramp_values = ramp_tensor:totable()
  near(ramp_values[1][1][1][1], 3, 0, "median even filter top-left")
  near(ramp_values[1][2][2][1], 7, 0, "median even filter center")
  session:close()
end)

test("median_filter2d preserves rank-2 and rank-3 constant images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3, 3, 2 }, "median_hwc")
  local grayscale = tf.placeholder(graph, "float32", { 3, 3 }, "median_hw")
  local filtered = tfa.image.median_filter2d(graph, input,
    { rank = 3, filter_shape = { 3, 3 }, name = "median_hwc_out" })
  local flat_filtered = tfa.image.median_filter2d(graph, grayscale,
    { rank = 2, filter_shape = { 3, 3 }, name = "median_hw_out" })
  local session = tf.Session.new(graph)
  local tensor, flat_tensor = unpack(session:run({
    [input] = {
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
    },
    [grayscale] = { { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 } },
  }, { filtered, flat_filtered }))
  assert_eq(table.concat(tensor:shape(), ","), "3,3,2")
  local values = tensor:totable()
  for row = 1, 3 do
    for column = 1, 3 do
      for channel = 1, 2 do
        near(values[row][column][channel], 1, 0,
          "median rank-3 constant image")
      end
    end
  end
  assert_eq(table.concat(flat_tensor:shape(), ","), "3,3")
  local flat_values = flat_tensor:totable()
  for row = 1, 3 do
    for column = 1, 3 do
      near(flat_values[row][column], 1, 0, "median rank-2 constant image")
    end
  end
  session:close()
end)

test("stochastic depth honors survival probability and training", function()
  local graph = tf.Graph.new()
  local shortcut = tf.placeholder(graph, "float32", { 2, 2 }, "sd_shortcut")
  local residual = tf.placeholder(graph, "float32", { 2, 2 }, "sd_residual")
  local training = tf.placeholder(graph, "bool", {}, "sd_training")
  local inference = tfa.layers.stochastic_depth(graph, shortcut, residual,
    { survival_probability = 0.5, training = false, name = "sd_inference" })
  local dropped = tfa.layers.stochastic_depth(graph, shortcut, residual,
    { survival_probability = 0, training = true, name = "sd_dropped" })
  local kept = tfa.layers.stochastic_depth(graph, shortcut, residual,
    { survival_probability = 1, training = true, name = "sd_kept" })
  local dynamic = tfa.layers.stochastic_depth(graph, shortcut, residual,
    { survival_probability = 0.5, training = training, seed = 7, seed2 = 11,
      name = "sd_dynamic" })
  local session = tf.Session.new(graph)
  local feeds = {
    [shortcut] = { { 1, 1 }, { 1, 1 } },
    [residual] = { { 1, 1 }, { 1, 1 } },
  }
  feeds[training] = false
  local values = session:run(feeds, { inference, dropped, kept, dynamic })
  near(values[1]:totable()[1][1], 1.5, 1e-6, "stochastic depth inference")
  near(values[2]:totable()[1][1], 1, 0, "stochastic depth dropped")
  near(values[3]:totable()[1][1], 2, 0, "stochastic depth kept")
  near(values[4]:totable()[1][1], 1.5, 1e-6,
    "stochastic depth dynamic inference")
  feeds[training] = true
  local train_value = session:run(feeds, { dynamic })[1]:totable()[1][1]
  assert_true(math.abs(train_value - 1.5) > 1e-6,
    "stochastic depth training should use a Bernoulli residual mask")
  session:close()
end)

test("npairs loss matches the normalized-adjacency softmax formula", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 4 }, "np_labels")
  local similarity = tf.placeholder(graph, "float32", { 4, 4 },
    "np_similarity")
  local multilabel = tf.placeholder(graph, "float32", { 4, 2 },
    "np_multilabel")
  local loss = tfa.losses.npairs_loss(graph, labels, similarity)
  local multilabel_loss = tfa.losses.npairs_multilabel_loss(graph, multilabel,
    similarity, { name = "npairs_multilabel" })
  local session = tf.Session.new(graph)
  local matrix = {
    { 2, 1, 0, 0 },
    { 1, 2, 0, 0 },
    { 0, 0, 2, 1 },
    { 0, 0, 1, 2 },
  }
  local function row_loss(row, first, second)
    local maximum = row[1]
    for index = 2, 4 do maximum = math.max(maximum, row[index]) end
    local total = 0
    for index = 1, 4 do total = total + math.exp(row[index] - maximum) end
    local log_total = math.log(total)
    local value = 0
    for _, index in ipairs({ first, second }) do
      value = value - 0.5 * (row[index] - maximum - log_total)
    end
    return value
  end
  local expected = (row_loss(matrix[1], 1, 2) + row_loss(matrix[2], 1, 2) +
    row_loss(matrix[3], 3, 4) + row_loss(matrix[4], 3, 4)) / 4
  local values = session:run({
    [labels] = { 0, 0, 1, 1 },
    [multilabel] = { { 1, 0 }, { 1, 0 }, { 0, 1 }, { 0, 1 } },
    [similarity] = matrix,
  }, { loss, multilabel_loss })
  near(values[1]:totable(), expected, 1e-6, "npairs loss")
  near(values[2]:totable(), expected, 1e-6, "npairs multilabel loss")
  assert_true(tfa.losses.NpairsLoss == tfa.losses.npairs_loss)
  assert_true(tfa.losses.NpairsMultilabelLoss ==
    tfa.losses.npairs_multilabel_loss)
  session:close()
end)

test("triplet semihard loss matches TensorFlow Addons examples", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 2 }, "tsh_labels")
  local embeddings = tf.placeholder(graph, "float32", { 2, 2 },
    "tsh_embeddings")
  local l2 = tfa.losses.triplet_semihard_loss(graph, labels, embeddings,
    { margin = 1, distance_metric = "L2", name = "tsh_l2" })
  local squared = tfa.losses.triplet_semihard_loss(graph, labels, embeddings,
    { margin = 1, distance_metric = "squared-L2", name = "tsh_squared" })
  local angular = tfa.losses.triplet_semihard_loss(graph, labels, embeddings,
    { margin = 1, distance_metric = "angular", name = "tsh_angular" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0 },
    [embeddings] = { { 0, 1 }, { 1, 0 } },
  }, { l2, squared, angular })
  near(values[1]:totable(), 1 + math.sqrt(2), 1e-6, "semihard L2")
  near(values[2]:totable(), 3, 1e-6, "semihard squared L2")
  near(values[3]:totable(), 2, 1e-6, "semihard angular")
  assert_true(tfa.losses.TripletSemiHardLoss ==
    tfa.losses.triplet_semihard_loss)
  session:close()
end)

test("triplet semihard mines the closest larger negative", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 6 }, "tsh_mine_labels")
  local embeddings = tf.placeholder(graph, "float32", { 6, 1 },
    "tsh_mine_embeddings")
  local l2 = tfa.losses.triplet_semihard_loss(graph, labels, embeddings,
    { margin = 1, distance_metric = "L2", name = "tsh_mine_l2" })
  local squared = tfa.losses.triplet_semihard_loss(graph, labels, embeddings,
    { margin = 1, distance_metric = "squared-L2", name = "tsh_mine_squared" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0, 1, 1, 2, 2 },
    [embeddings] = { { 0 }, { 1 }, { 2 }, { 3 }, { 4 }, { 8 } },
  }, { l2, squared })
  near(values[1]:totable(), 1 / 6, 1e-6, "semihard mined L2")
  near(values[2]:totable(), 1 / 6, 1e-6, "semihard mined squared L2")
  session:close()
end)

test("filter response normalization normalizes spatial responses", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2 }, "frn_input")
  local layer = tfa.layers.filter_response_normalization(graph, input,
    { input_shape = { 1, 2, 2, 2 }, name = "frn" })
  local learned = tfa.layers.filter_response_normalization(graph, input,
    { input_shape = { 1, 2, 2, 2 }, learned_epsilon = true,
      name = "frn_learned" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  session:run({}, {}, { unpack(learned.initializers) })
  local values = session:run({ [input] = { {
    { { 1, 2 }, { 2, 2 } },
    { { 3, 2 }, { 4, 2 } },
  } } }, { layer.output, learned.output })
  local output = values[1]:totable()
  assert_eq(table.concat(values[1]:shape(), ","), "1,2,2,2")
  local first_denominator = math.sqrt(7.5 + 1e-6)
  near(output[1][1][1][1], 1 / first_denominator, 1e-6, "frn value 1")
  near(output[1][1][2][1], 2 / first_denominator, 1e-6, "frn value 2")
  near(output[1][2][1][1], 3 / first_denominator, 1e-6, "frn value 3")
  near(output[1][2][2][1], 4 / first_denominator, 1e-6, "frn value 4")
  local second_denominator = math.sqrt(4 + 1e-6)
  near(output[1][1][1][2], 2 / second_denominator, 1e-6, "frn channel two")
  assert_true(values[2]:totable()[1][1][1][1] ==
    values[2]:totable()[1][1][1][1], "learned epsilon produced NaN")
  assert_true(tfa.layers.FilterResponseNormalization ==
    tfa.layers.filter_response_normalization)
  session:close()
end)

test("hamming loss matches the multiclass and multilabel examples", function()
  local graph = tf.Graph.new()
  local multiclass_labels = tf.placeholder(graph, "float32", { 4, 4 },
    "hamming_mc_labels")
  local multiclass_predictions = tf.placeholder(graph, "float32", { 4, 4 },
    "hamming_mc_predictions")
  local multilabel_labels = tf.placeholder(graph, "int32", { 3, 4 },
    "hamming_ml_labels")
  local multilabel_predictions = tf.placeholder(graph, "float32", { 3, 4 },
    "hamming_ml_predictions")
  local actuals = tf.placeholder(graph, "int32", { 4 }, "hamming_actuals")
  local guesses = tf.placeholder(graph, "int32", { 4 }, "hamming_guesses")
  local multiclass = tfa.metrics.hamming_loss(graph, multiclass_predictions,
    multiclass_labels, { mode = "multiclass", threshold = 0.6,
      name = "hamming_mc" })
  local multilabel = tfa.metrics.hamming_loss(graph, multilabel_predictions,
    multilabel_labels, { mode = "multilabel", threshold = 0.8,
      name = "hamming_ml" })
  local distance = tfa.metrics.hamming_distance(graph, actuals, guesses,
    { name = "hamming_distance" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [multiclass_labels] = {
      { 1, 0, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 }, { 0, 1, 0, 0 },
    },
    [multiclass_predictions] = {
      { 0.8, 0.1, 0.1, 0.0 }, { 0.2, 0.0, 0.8, 0.0 },
      { 0.05, 0.05, 0.1, 0.8 }, { 1.0, 0.0, 0.0, 0.0 },
    },
    [multilabel_labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 1 },
      { 0, 0, 0, 1 } },
    [multilabel_predictions] = { { 0.82, 0.5, 0.90, 0 }, { 0, 1, 0.4, 0.98 },
      { 0.89, 0.79, 0, 0.3 } },
    [actuals] = { 1, 1, 0, 0 },
    [guesses] = { 1, 0, 0, 0 },
  }, { multiclass, multilabel, distance })
  near(values[1]:totable(), 0.25, 1e-6, "multiclass hamming loss")
  near(values[2]:totable(), 1 / 6, 1e-6, "multilabel hamming loss")
  near(values[3]:totable(), 0.25, 1e-6, "hamming distance")
  assert_true(tfa.metrics.HammingLoss == tfa.metrics.hamming_loss)
  session:close()
end)

test("mean_filter2d preserves mass and supports even filters", function()
  local graph = tf.Graph.new()
  local impulse = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "mean_impulse")
  local ramp = tf.placeholder(graph, "float32", { 3, 3 }, "mean_ramp")
  local flat = tf.placeholder(graph, "float32", { 3, 3, 2 }, "mean_flat")
  local blurred = tfa.image.mean_filter2d(graph, impulse,
    { filter_shape = { 3, 3 }, padding = "CONSTANT", constant_values = 0,
      name = "mean_impulse_out" })
  local even = tfa.image.mean_filter2d(graph, ramp,
    { rank = 2, filter_shape = { 2, 2 }, padding = "CONSTANT",
      constant_values = 0, name = "mean_even_out" })
  local channel = tfa.image.mean_filter2d(graph, flat,
    { rank = 3, filter_shape = { 3, 3 }, padding = "REFLECT",
      name = "mean_channel_out" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [impulse] = { {
      { { 0 }, { 0 }, { 0 } },
      { { 0 }, { 1 }, { 0 } },
      { { 0 }, { 0 }, { 0 } },
    } },
    [ramp] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } },
    [flat] = {
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
      { { 1, 1 }, { 1, 1 }, { 1, 1 } },
    },
  }, { blurred, even, channel })
  assert_eq(table.concat(values[1]:shape(), ","), "1,3,3,1")
  local impulse_values = values[1]:totable()
  local total = 0
  for row = 1, 3 do
    for column = 1, 3 do
      near(impulse_values[1][row][column][1], 1 / 9, 1e-6,
        "mean impulse value")
      total = total + impulse_values[1][row][column][1]
    end
  end
  near(total, 1, 1e-6, "mean impulse mass")
  local even_values = values[2]:totable()
  near(even_values[1][1], 3, 1e-6, "mean even top-left")
  near(even_values[2][2], 7, 1e-6, "mean even center")
  assert_eq(table.concat(values[3]:shape(), ","), "3,3,2")
  for row = 1, 3 do
    for column = 1, 3 do
      for channel_index = 1, 2 do
        near(values[3]:totable()[row][column][channel_index], 1, 1e-6,
          "mean rank-3 constant image")
      end
    end
  end
  session:close()
end)

test("hinge loss matches the margin formula and reductions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "hinge_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "hinge_predictions")
  local elementwise = tfa.losses.hinge(graph, labels, predictions,
    { reduction = "none", name = "hinge_none" })
  local mean = tfa.losses.hinge(graph, labels, predictions,
    { name = "hinge_mean" })
  local total = tfa.losses.hinge(graph, labels, predictions,
    { reduction = "sum", name = "hinge_sum" })
  local custom = tfa.losses.hinge(graph, labels, predictions,
    { margin = 0.5, name = "hinge_custom" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { -1, 1, 1, -1 },
    [predictions] = { 0.5, 2, -0.5, 1 },
  }, { elementwise, mean, total, custom })
  local expected = { 1.5, 0, 1.5, 2 }
  local actual = values[1]:totable()
  for index = 1, 4 do
    near(actual[index], expected[index], 1e-6,
      "hinge element " .. index)
  end
  near(values[2]:totable(), 1.25, 1e-6, "hinge mean")
  near(values[3]:totable(), 5, 1e-6, "hinge sum")
  near(values[4]:totable(), 0.875, 1e-6, "hinge custom margin")
  assert_true(tfa.losses.Hinge == tfa.losses.hinge)
  assert_true(tfa.losses.hinge_loss == tfa.losses.hinge)
  session:close()
end)

test("KL divergence matches the last-axis formula and reductions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "kl_labels")
  local predictions = tf.placeholder(graph, "float32", { 3, 3 },
    "kl_predictions")
  local elementwise = tfa.losses.kl_divergence(graph, labels, predictions,
    { reduction = "none", name = "kl_none" })
  local mean = tfa.losses.kl_divergence(graph, labels, predictions,
    { name = "kl_mean" })
  local total = tfa.losses.kl_divergence(graph, labels, predictions,
    { reduction = "sum", name = "kl_sum" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { { 0.5, 0.5, 0 }, { 0, 1, 0 }, { 0, 0, 0 } },
    [predictions] = { { 0.25, 0.75, 0 }, { 0, 0.5, 0.5 },
      { 0, 0, 0 } },
  }, { elementwise, mean, total })
  local first = 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
  local second = math.log(2)
  local actual = values[1]:totable()
  near(actual[1], first, 1e-6, "KL first example")
  near(actual[2], second, 1e-6, "KL second example")
  near(actual[3], 0, 0, "KL zero labels")
  near(values[2]:totable(), (first + second) / 3, 1e-6, "KL mean")
  near(values[3]:totable(), first + second, 1e-6, "KL sum")
  assert_true(tfa.losses.KLDivergence == tfa.losses.kl_divergence)
  assert_true(tfa.losses.kl_divergence_loss == tfa.losses.kl_divergence)
  session:close()
end)

test("precision matches binary and multiclass counts", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "precision_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "precision_predictions")
  local classes = tf.placeholder(graph, "int32", { 5 },
    "precision_classes")
  local class_labels = tf.placeholder(graph, "float32", { 5, 3 },
    "precision_class_labels")
  local outputs = {
    tfa.metrics.precision(graph, predictions, labels,
      { threshold = 0.5, name = "precision_binary" }),
    tfa.metrics.precision(graph, predictions, labels,
      { threshold = 0.75, name = "precision_threshold" }),
    tfa.metrics.precision(graph, classes, class_labels,
      { average = "macro", name = "precision_macro" }),
    tfa.metrics.precision(graph, classes, class_labels,
      { average = "micro", name = "precision_micro" }),
    tfa.metrics.precision(graph, classes, class_labels,
      { average = "weighted", name = "precision_weighted" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.7, 0.8, 0.1 },
    [classes] = { 0, 0, 1, 2, 2 },
    [class_labels] = { { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 },
      { 0, 1, 0 }, { 0, 0, 1 } },
  }, outputs)
  near(values[1]:totable(), 2 / 3, 1e-6, "binary precision")
  near(values[2]:totable(), 1 / 2, 1e-6, "thresholded precision")
  near(values[3]:totable(), 1 / 2, 1e-6, "macro precision")
  near(values[4]:totable(), 3 / 5, 1e-6, "micro precision")
  near(values[5]:totable(), 7 / 10, 1e-6, "weighted precision")
  assert_true(tfa.metrics.Precision == tfa.metrics.precision)
  session:close()
end)

test("recall matches binary and multiclass counts", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "recall_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "recall_predictions")
  local classes = tf.placeholder(graph, "int32", { 5 }, "recall_classes")
  local class_labels = tf.placeholder(graph, "float32", { 5, 3 },
    "recall_class_labels")
  local outputs = {
    tfa.metrics.recall(graph, predictions, labels,
      { threshold = 0.5, name = "recall_binary" }),
    tfa.metrics.recall(graph, predictions, labels,
      { threshold = 0.75, name = "recall_threshold" }),
    tfa.metrics.recall(graph, classes, class_labels,
      { average = "macro", name = "recall_macro" }),
    tfa.metrics.recall(graph, classes, class_labels,
      { average = "micro", name = "recall_micro" }),
    tfa.metrics.recall(graph, classes, class_labels,
      { average = "weighted", name = "recall_weighted" }),
  }
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.7, 0.8, 0.1 },
    [classes] = { 0, 0, 1, 2, 2 },
    [class_labels] = { { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 },
      { 0, 1, 0 }, { 0, 0, 1 } },
  }, outputs)
  near(values[1]:totable(), 1, 1e-6, "binary recall")
  near(values[2]:totable(), 1 / 2, 1e-6, "thresholded recall")
  near(values[3]:totable(), 5 / 9, 1e-6, "macro recall")
  near(values[4]:totable(), 3 / 5, 1e-6, "micro recall")
  near(values[5]:totable(), 3 / 5, 1e-6, "weighted recall")
  assert_true(tfa.metrics.Recall == tfa.metrics.recall)
  session:close()
end)

test("sobel_edges matches reflected depthwise Sobel gradients", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 2 },
    "sobel_input")
  local edges = tfa.image.sobel_edges(graph, input, { name = "sobel" })
  local session = tf.Session.new(graph)
  local tensor = session:run({ [input] = { {
    { { 1, 3 }, { 2, 3 }, { 3, 3 } },
    { { 4, 3 }, { 5, 3 }, { 6, 3 } },
    { { 7, 3 }, { 8, 3 }, { 9, 3 } },
  } } }, { edges })[1]
  assert_eq(table.concat(tensor:shape(), ","), "1,3,3,2,2")
  local values = tensor:totable()
  near(values[1][2][2][1][1], 24, 1e-6, "sobel dy at center")
  near(values[1][2][2][1][2], 8, 1e-6, "sobel dx at center")
  for row = 1, 3 do
    for column = 1, 3 do
      near(values[1][row][column][2][1], 0, 0,
        "sobel constant dy")
      near(values[1][row][column][2][2], 0, 0,
        "sobel constant dx")
    end
  end
  session:close()
end)

test("AUC matches the Keras threshold sweep and PR interpolation", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "auc_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "auc_predictions")
  local perfect_labels = tf.placeholder(graph, "float32", { 4 },
    "auc_perfect_labels")
  local perfect_predictions = tf.placeholder(graph, "float32", { 4 },
    "auc_perfect_predictions")
  local logits = tf.placeholder(graph, "float32", { 2 }, "auc_logit_inputs")
  local logit_labels = tf.placeholder(graph, "float32", { 2 },
    "auc_logit_labels")
  local roc = tfa.metrics.auc(graph, predictions, labels,
    { num_thresholds = 3, name = "auc_roc" })
  local pr = tfa.metrics.auc(graph, perfect_predictions, perfect_labels,
    { num_thresholds = 3, curve = "PR", name = "auc_pr" })
  local logit_roc = tfa.metrics.auc(graph, logits, logit_labels,
    { num_thresholds = 3, from_logits = true, name = "auc_logits" })
  local minor = tfa.metrics.auc(graph, predictions, labels,
    { num_thresholds = 3, summation_method = "minoring", name = "auc_minor" })
  local major = tfa.metrics.auc(graph, predictions, labels,
    { num_thresholds = 3, summation_method = "majoring", name = "auc_major" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0, 1, 1 },
    [predictions] = { 0, 0.5, 0.3, 0.9 },
    [perfect_labels] = { 0, 0, 1, 1 },
    [perfect_predictions] = { 0.1, 0.2, 0.8, 0.9 },
    [logits] = { -10, 10 },
    [logit_labels] = { 0, 1 },
  }, { roc, pr, logit_roc, minor, major })
  near(values[1]:totable(), 0.75, 1e-6, "ROC AUC")
  near(values[2]:totable(), 1, 1e-6, "PR AUC")
  near(values[3]:totable(), 1, 1e-6, "logit ROC AUC")
  near(values[4]:totable(), 0.5, 1e-6, "minor ROC AUC")
  near(values[5]:totable(), 1, 1e-6, "major ROC AUC")
  session:close()
end)

test("sensitivity and specificity honor their operating constraints", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "operating_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "operating_predictions")
  local sensitivity = tfa.metrics.sensitivity_at_specificity(graph,
    predictions, labels, 0.5, { name = "sensitivity_at_half" })
  local specificity = tfa.metrics.specificity_at_sensitivity(graph,
    predictions, labels, { sensitivity = 0.5, name = "specificity_at_half" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 0, 0, 0, 1, 1 },
    [predictions] = { 0, 0.3, 0.8, 0.3, 0.8 },
  }, { sensitivity, specificity })
  near(values[1]:totable(), 0.5, 1e-6, "sensitivity at 0.5 specificity")
  near(values[2]:totable(), 2 / 3, 1e-6, "specificity at 0.5 sensitivity")
  assert_true(tfa.metrics.SensitivityAtSpecificity ==
    tfa.metrics.sensitivity_at_specificity)
  assert_true(tfa.metrics.SpecificityAtSensitivity ==
    tfa.metrics.specificity_at_sensitivity)
  session:close()
end)

test("noisy dense applies factorised noise to its mean weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "noisy_input")
  local noise_kernel = tf.placeholder(graph, "float32", { 2, 3 },
    "noise_kernel")
  local noise_bias = tf.placeholder(graph, "float32", { 3 }, "noise_bias")
  local layer = tfa.layers.noisy_dense(graph, input, 3,
    { input_shape = { 2, 2 }, noise_kernel = noise_kernel,
      noise_bias = noise_bias, name = "noisy" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local values = session:run({
    [input] = { { 1, 2 }, { 3, 4 } },
    [noise_kernel] = { { 1, 0, 0 }, { 0, 1, 0 } },
    [noise_bias] = { 1, 2, 3 },
  }, { layer.output, layer.kernel, layer.bias })
  local output = values[1]:totable()
  local kernel = values[2]:totable()
  local bias = values[3]:totable()
  local rows = { { 1, 2 }, { 3, 4 } }
  for row = 1, 2 do
    for unit = 1, 3 do
      local expected = bias[unit]
      for feature = 1, 2 do
        expected = expected + rows[row][feature] * kernel[feature][unit]
      end
      near(output[row][unit], expected, 1e-6,
        "noisy dense output " .. row .. "," .. unit)
    end
  end
  assert_eq(#layer.variables, 4)
  assert_eq(#layer.initializers, 4)
  assert_true(tfa.layers.NoisyDense == tfa.layers.noisy_dense)
  session:close()
end)

test("noisy dense supports independent noise and disabled noise", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "noisy_variants")
  local removed = tfa.layers.noisy_dense(graph, input, 3,
    { input_shape = { 2, 2 }, remove_noise = true,
      name = "noisy_removed" })
  local independent = tfa.layers.noisy_dense(graph, input, 3,
    { input_shape = { 2, 2 }, use_factorised = false, activation = "relu",
      seed = 7, name = "noisy_independent" })
  local no_bias = tfa.layers.noisy_dense(graph, input, 3,
    { input_shape = { 2, 2 }, use_bias = false, remove_noise = true,
      name = "noisy_no_bias" })
  local initializers = {}
  for _, set in ipairs({ removed.initializers, independent.initializers,
      no_bias.initializers }) do
    for _, initializer in ipairs(set) do
      initializers[#initializers + 1] = initializer
    end
  end
  local session = tf.Session.new(graph)
  session:run({}, {}, initializers)
  local values = session:run({ [input] = { { 1, -2 }, { 3, 4 } } },
    { removed.kernel, removed.mu_kernel.read, independent.output,
      independent.kernel, independent.bias })
  local kernel = values[1]:totable()
  local mean = values[2]:totable()
  for feature = 1, 2 do
    for unit = 1, 3 do
      near(kernel[feature][unit], mean[feature][unit], 0,
        "removed-noise kernel")
    end
  end
  assert_eq(table.concat(values[3]:shape(), ","), "2,3")
  assert_eq(no_bias.bias, nil)
  assert_eq(#no_bias.initializers, 2)
  session:close()
end)

test("translate shifts images and fills outside pixels", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "translate_input")
  local shifted = tfa.image.translate(graph, input, { 1, 0 },
    { fill_value = 9, name = "translate_right" })
  local session = tf.Session.new(graph)
  local tensor = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 } },
    { { 4 }, { 5 }, { 6 } },
    { { 7 }, { 8 }, { 9 } },
  } } }, { shifted })[1]
  assert_eq(table.concat(tensor:shape(), ","), "1,3,3,1")
  local values = tensor:totable()[1]
  local expected = {
    { 9, 1, 2 },
    { 9, 4, 5 },
    { 9, 7, 8 },
  }
  for row = 1, 3 do
    for column = 1, 3 do
      near(values[row][column][1], expected[row][column], 0,
        "translated pixel " .. row .. "," .. column)
    end
  end
  assert_true(tfa.image.Translate == tfa.image.translate)
  session:close()
end)

test("translate accepts rank-3 images and per-image translations", function()
  local graph = tf.Graph.new()
  local image = tf.placeholder(graph, "float32", { 2, 2, 1 }, "translate_hwc")
  local batched = tf.placeholder(graph, "float32", { 2, 2, 2, 1 },
    "translate_batch")
  local moved = tfa.image.translate(graph, image, { 1, 0 },
    { rank = 3, interpolation = "nearest", name = "translate_rank3" })
  local batch_moved = tfa.image.translate(graph, batched,
    { { 1, 0 }, { 0, 1 } }, { name = "translate_batch" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [image] = { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    [batched] = {
      { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
      { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    },
  }, { moved, batch_moved })
  assert_eq(table.concat(values[1]:shape(), ","), "2,2,1")
  near(values[1]:totable()[1][2][1], 1, 0, "rank-3 translation")
  assert_eq(table.concat(values[2]:shape(), ","), "2,2,2,1")
  near(values[2]:totable()[1][1][1][1], 0, 0, "first batch fill")
  near(values[2]:totable()[2][2][1][1], 1, 0, "second batch shift down")
  session:close()
end)

test("precision and recall at operating points match Keras examples", function()
  local graph = tf.Graph.new()
  local recall_labels = tf.placeholder(graph, "float32", { 5 },
    "par_labels")
  local recall_predictions = tf.placeholder(graph, "float32", { 5 },
    "par_predictions")
  local precision_labels = tf.placeholder(graph, "float32", { 4 },
    "rap_labels")
  local precision_predictions = tf.placeholder(graph, "float32", { 4 },
    "rap_predictions")
  local precision = tfa.metrics.precision_at_recall(graph,
    recall_predictions, recall_labels, 0.5, { name = "par" })
  local recall = tfa.metrics.recall_at_precision(graph, precision_predictions,
    precision_labels, { precision = 0.8, name = "rap" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [recall_labels] = { 0, 0, 0, 1, 1 },
    [recall_predictions] = { 0, 0.3, 0.8, 0.3, 0.8 },
    [precision_labels] = { 0, 0, 1, 1 },
    [precision_predictions] = { 0, 0.5, 0.3, 0.9 },
  }, { precision, recall })
  near(values[1]:totable(), 0.5, 1e-6, "precision at 0.5 recall")
  near(values[2]:totable(), 0.5, 1e-6, "recall at 0.8 precision")
  assert_true(tfa.metrics.PrecisionAtRecall ==
    tfa.metrics.precision_at_recall)
  assert_true(tfa.metrics.RecallAtPrecision ==
    tfa.metrics.recall_at_precision)
  session:close()
end)

test("ConditionalGradient applies the Frobenius-norm update", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1, 2 } }, "cg_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1, 0.1 } }, "cg_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "cg_weighted", "float32"), { 0, 1 }, "cg_loss", "float32")
  local targets, gradients, state = tfa.optimizers.ConditionalGradient(graph,
    loss, { weight }, { learning_rate = 0.5, lambda_ = 0.01, name = "cg" })
  assert_eq(#targets, 1)
  assert_eq(#gradients, 1)
  assert_eq(#state.initializers, 0)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  session:run({}, {}, targets)
  local values = session:run({}, { weight.read })[1]:totable()[1]
  local norm = math.sqrt(0.1 * 0.1 + 0.1 * 0.1)
  for index = 1, 2 do
    local original = index
    local expected = original * 0.5 - 0.5 * 0.01 * 0.1 / (norm + 1e-7)
    near(values[index], expected, 1e-6,
      "conditional gradient value " .. index)
  end
  session:close()
end)

test("random_hsv_in_yiq matches identity and saturation math", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 3 },
    "hsv_input")
  local identity = tfa.image.random_hsv_in_yiq(graph, input,
    { name = "hsv_identity" })
  local grayscale = tfa.image.random_hsv_in_yiq(graph, input,
    { lower_saturation = 0, upper_saturation = 0, name = "hsv_gray" })
  local random = tfa.image.random_hsv_in_yiq(graph, input,
    { max_delta_hue = 0.25, lower_saturation = 0.8, upper_saturation = 1.2,
      lower_value = 0.8, upper_value = 1.2, seed = 11, name = "hsv_random" })
  local pixels = {
    { { 1, 0, 0 }, { 0, 1, 0 } },
    { { 0, 0, 1 }, { 1, 1, 1 } },
  }
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { pixels } },
    { identity, grayscale, random })
  local identity_values = values[1]:totable()[1]
  local gray_values = values[2]:totable()[1]
  for row = 1, 2 do
    for column = 1, 2 do
      local pixel = pixels[row][column]
      local luminance = 0.299 * pixel[1] + 0.587 * pixel[2] +
        0.114 * pixel[3]
      for channel = 1, 3 do
        near(identity_values[row][column][channel], pixel[channel], 1e-5,
          "HSV identity")
        near(gray_values[row][column][channel], luminance, 1e-5,
          "HSV saturation zero")
      end
    end
  end
  assert_eq(table.concat(values[3]:shape(), ","), "1,2,2,3")
  local random_values = values[3]:totable()[1]
  for row = 1, 2 do
    for column = 1, 2 do
      for channel = 1, 3 do
        local value = random_values[row][column][channel]
        assert_true(value == value and value ~= math.huge and
          value ~= -math.huge, "random HSV should stay finite")
      end
    end
  end
  assert_true(tfa.image.RandomHSVInYIQ == tfa.image.random_hsv_in_yiq)
  session:close()
end)

test("rotate matches identity and quarter-turn transforms", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "rotate_input")
  local batch = tf.placeholder(graph, "float32", { 2, 2, 2, 1 },
    "rotate_batch")
  local identity = tfa.image.rotate(graph, input, 0, { name = "rotate_zero" })
  local quarter = tfa.image.rotate(graph, input, math.pi / 2,
    { name = "rotate_quarter" })
  local per_image = tfa.image.rotate(graph, batch, { 0, math.pi / 2 },
    { name = "rotate_batch" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [input] = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    [batch] = {
      { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
      { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    },
  }, { identity, quarter, per_image })
  local expected_identity = { { 1, 2 }, { 3, 4 } }
  local expected_quarter = { { 2, 4 }, { 1, 3 } }
  for row = 1, 2 do
    for column = 1, 2 do
      near(values[1]:totable()[1][row][column][1],
        expected_identity[row][column], 0, "identity rotation")
      near(values[2]:totable()[1][row][column][1],
        expected_quarter[row][column], 0, "quarter rotation")
      near(values[3]:totable()[2][row][column][1],
        expected_quarter[row][column], 0, "batch quarter rotation")
    end
  end
  assert_true(tfa.image.Rotate == tfa.image.rotate)
  session:close()
end)

test("Poincare normalization projects vectors into the unit ball", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3, 2 }, "poincare_input")
  local layer = tfa.layers.poincare_normalize(graph, input,
    { axis = 1, epsilon = 1e-5, name = "poincare" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = {
    { 3, 4 },
    { 0.1, 0.2 },
    { 0, 0 },
  } }, { layer.output })[1]:totable()
  local boundary = 1 - 1e-5
  near(values[1][1], boundary * 3 / 5, 1e-6, "Poincare first coordinate")
  near(values[1][2], boundary * 4 / 5, 1e-6, "Poincare second coordinate")
  near(values[2][1], 0.1, 1e-6, "Poincare inside ball first")
  near(values[2][2], 0.2, 1e-6, "Poincare inside ball second")
  near(values[3][1], 0, 0, "Poincare zero vector first")
  near(values[3][2], 0, 0, "Poincare zero vector second")
  assert_true(tfa.layers.PoincareNormalize ==
    tfa.layers.poincare_normalize)
  session:close()
end)

test("bilinear_resize interpolates rank-4 images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "bilinear_input")
  local resized = tfa.image.bilinear_resize(graph, input, 2, 2,
    "bilinear_resize", { half_pixel_centers = false })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, { resized })[1]:totable()[1]
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "2,2,1")
  near(values[1][1][1], 1, 0, "bilinear top-left")
  near(values[1][2][1], 3, 0, "bilinear top-right")
  near(values[2][1][1], 9, 0, "bilinear bottom-left")
  near(values[2][2][1], 11, 0, "bilinear bottom-right")
  assert_true(tfa.image.BilinearResize == tfa.image.bilinear_resize)
  session:close()
end)

test("area_resize averages source pixels", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "area_input")
  local resized = tfa.image.area_resize(graph, input, 2, 2, "area_resize")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, { resized })[1]:totable()[1]
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "2,2,1")
  near(values[1][1][1], 3.5, 1e-6, "area top-left")
  near(values[1][2][1], 5.5, 1e-6, "area top-right")
  near(values[2][1][1], 11.5, 1e-6, "area bottom-left")
  near(values[2][2][1], 13.5, 1e-6, "area bottom-right")
  assert_true(tfa.image.AreaResize == tfa.image.area_resize)
  session:close()
end)

test("adjust_saturation scales HSV saturation", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 2, 3 },
    "saturation_input")
  local grayscale = tfa.image.adjust_saturation(graph, input, 0, "sat_zero")
  local identity = tfa.image.adjust_saturation(graph, input, 1, "sat_one")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { {
    { 1, 0, 0 }, { 0.2, 0.4, 0.8 },
  } } } }, { grayscale, identity })
  local gray = values[1]:totable()[1][1]
  local original = values[2]:totable()[1][1]
  near(gray[1][1], 1, 1e-6, "red saturation zero")
  near(gray[1][2], 1, 1e-6, "red saturation zero green")
  near(gray[1][3], 1, 1e-6, "red saturation zero blue")
  near(gray[2][1], 0.8, 1e-6, "mixed saturation zero")
  near(gray[2][2], 0.8, 1e-6, "mixed saturation zero green")
  near(gray[2][3], 0.8, 1e-6, "mixed saturation zero blue")
  near(original[2][1], 0.2, 1e-6, "saturation one red")
  near(original[2][2], 0.4, 1e-6, "saturation one green")
  near(original[2][3], 0.8, 1e-6, "saturation one blue")
  assert_true(tfa.image.AdjustSaturation == tfa.image.adjust_saturation)
  session:close()
end)

test("MovingAverage tracks and assigns averaged weights", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1, 2 } }, "ma_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1, 0.1 } }, "ma_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "ma_weighted", "float32"), { 0, 1 }, "ma_loss", "float32")
  local optimizer = tfa.optimizers.MovingAverage("gradient_descent",
    { learning_rate = 1, average_decay = 0.5, name = "moving_average" })
  local targets, gradients, state = optimizer(graph, loss, { weight })
  assert_eq(#targets, 3)
  assert_eq(#gradients, 1)
  assert_eq(#state.average_variables, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  session:run({}, {}, targets)
  local fast = session:run({}, { weight.read })[1]:totable()[1]
  near(fast[1], 0.8, 1e-6, "moving average fast first")
  near(fast[2], 1.8, 1e-6, "moving average fast second")
  session:run({}, {}, state.assign_averages)
  local averaged = session:run({}, { weight.read })[1]:totable()[1]
  near(averaged[1], 0.875, 1e-6, "moving average assigned first")
  near(averaged[2], 1.875, 1e-6, "moving average assigned second")
  session:close()
end)

test("snake activation matches the periodic formula", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3 }, "snake_input")
  local output = tfa.activations.snake(graph, input, 1, "snake")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { -1, 0, 1 } }, { output })[1]
    :totable()
  near(values[1], -0.29192656, 1e-6, "snake negative")
  near(values[2], 0, 1e-6, "snake zero")
  near(values[3], 1.7080734, 1e-6, "snake positive")
  session:close()
end)

test("TLU applies learned thresholds and affine slopes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3 }, "tlu_input")
  local layer = tfa.layers.tlu(graph, input,
    { input_shape = { 2, 3 }, tau = 0.5, affine = true, alpha = 0.25,
      name = "tlu" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local values = session:run({ [input] = {
    { -1, 0, 1 },
    { 2, -2, 0 },
  } }, { layer.output })[1]:totable()
  local expected = {
    { 0.25, 0.5, 1 },
    { 2, 0, 0.5 },
  }
  for row = 1, 2 do
    for column = 1, 3 do
      near(values[row][column], expected[row][column], 1e-6,
        "TLU " .. row .. "," .. column)
    end
  end
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.TLU == tfa.layers.tlu)
  session:close()
end)

test("polynomial crossing builds the Deep & Cross interaction", function()
  local graph = tf.Graph.new()
  local x0 = tf.placeholder(graph, "float32", { 2, 2 }, "cross_x0")
  local x = tf.placeholder(graph, "float32", { 2, 2 }, "cross_x")
  local layer = tfa.layers.polynomial_crossing(graph, x0, x,
    { input_shape = { 2, 2 }, diag_scale = 0.5, name = "cross" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local values = session:run({
    [x0] = { { 1, 2 }, { 3, 4 } },
    [x] = { { 0.5, 1 }, { 1.5, 2 } },
  }, { layer.output, layer.kernel.read, layer.bias.read })
  local kernel = values[2]:totable()
  local bias = values[3]:totable()
  local original = { { 1, 2 }, { 3, 4 } }
  local previous = { { 0.5, 1 }, { 1.5, 2 } }
  local output = values[1]:totable()
  for row = 1, 2 do
    for column = 1, 2 do
      local product = 0
      for feature = 1, 2 do
        product = product + previous[row][feature] * kernel[feature][column]
      end
      product = product + 0.5 * previous[row][column]
      local expected = original[row][column] * product +
        previous[row][column] + bias[column]
      near(output[row][column], expected, 1e-6,
        "polynomial crossing " .. row .. "," .. column)
    end
  end
  assert_true(tfa.layers.PolynomialCrossing ==
    tfa.layers.polynomial_crossing)
  session:close()
end)

test("sharpness preserves identity and smooths with factor zero", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "sharpness_input")
  local identity = tfa.image.sharpness(graph, input, 1, "sharp_identity")
  local smoothed = tfa.image.sharpness(graph, input, 0, "sharp_smooth")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } },
    { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } },
    { { 0 }, { 0 }, { 1 }, { 0 }, { 0 } },
    { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } },
    { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } },
  } } }, { identity, smoothed })
  local identity_values = values[1]:totable()[1]
  local smooth_values = values[2]:totable()[1]
  near(identity_values[3][3][1], 1, 0, "sharpness identity center")
  near(identity_values[1][1][1], 0, 0, "sharpness identity border")
  near(smooth_values[3][3][1], 5 / 13, 1e-6, "sharpness smooth center")
  near(smooth_values[2][3][1], 1 / 13, 1e-6, "sharpness smooth edge")
  assert_eq(table.concat(values[2]:shape(), ","), "1,5,5,1")
  assert_true(tfa.image.Sharpness == tfa.image.sharpness)
  session:close()
end)

test("Yogi matches its first adaptive update", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "yogi_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "yogi_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "yogi_weighted", "float32"), { 0, 1 }, "yogi_loss", "float32")
  local targets, gradients, state = tfa.optimizers.Yogi(graph, loss,
    { weight }, { learning_rate = 0.01, name = "yogi" })
  assert_eq(#gradients, 1)
  assert_eq(#state.variables, 4)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  local values = session:run({}, {
    weight.read, state.beta1_power.read, state.beta2_power.read,
    state.variables[3].read, state.variables[4].read,
  })
  local beta1, beta2, epsilon, learning_rate = 0.9, 0.999, 1e-3, 0.01
  local squared = 0.1 * 0.1
  local accumulator = 1e-6 + (1 - beta2) * squared
  local corrected_lr = learning_rate * math.sqrt(1 - beta2) / (1 - beta1)
  local per_coordinate = corrected_lr / (math.sqrt(accumulator) + epsilon)
  local expected = 1 - per_coordinate * ((1 - beta1) * 0.1)
  near(values[1]:totable()[1][1], expected, 1e-6, "Yogi weight")
  near(values[2]:totable(), beta1 * beta1, 1e-6, "Yogi beta1 power")
  near(values[3]:totable(), beta2 * beta2, 1e-6, "Yogi beta2 power")
  near(values[4]:totable()[1][1], accumulator, 1e-9, "Yogi accumulator")
  near(values[5]:totable()[1][1], (1 - beta1) * 0.1, 1e-8, "Yogi momentum")
  session:close()
end)

test("transform applies projective rows and output shapes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "transform_input")
  local identity = tfa.image.transform(graph, input,
    { 1, 0, 0, 0, 1, 0, 0, 0 }, { name = "transform_identity" })
  local shifted = tfa.image.transform(graph, input,
    { 1, 0, -1, 0, 1, 0, 0, 0 }, { name = "transform_shift" })
  local resized = tfa.image.transform(graph, input,
    { 1, 0, 0, 0, 1, 0, 0, 0 },
    { name = "transform_resize", output_shape = { 3, 3 } })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, { identity, shifted, resized })
  near(values[1]:totable()[1][1][1][1], 1, 0, "transform identity")
  near(values[2]:totable()[1][1][1][1], 0, 0, "transform shift fill")
  near(values[2]:totable()[1][1][2][1], 1, 0, "transform shift value")
  assert_eq(table.concat(values[3]:shape(), ","), "1,3,3,1")
  assert_true(tfa.image.Transform == tfa.image.transform)
  session:close()
end)

test("cutout masks a requested rectangle", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "cutout_input")
  local output = tfa.image.cutout(graph, input, { 2, 2 }, { 1, 1 },
    { name = "cutout", constant_values = 9 })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 } },
    { { 4 }, { 5 }, { 6 } },
    { { 7 }, { 8 }, { 9 } },
  } } }, output)[1]
  local expected = {
    { 9, 9, 3 },
    { 9, 9, 6 },
    { 7, 8, 9 },
  }
  for row = 1, 3 do
    for column = 1, 3 do
      near(values[row][column][1], expected[row][column], 0,
        "cutout " .. row .. "," .. column)
    end
  end
  assert_true(tfa.image.Cutout == tfa.image.cutout)
end)

test("random_cutout masks each batch image", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 4, 4, 1 },
    "random_cutout_input")
  local output = tfa.image.random_cutout(graph, input, { 2, 2 },
    { name = "random_cutout", constant_values = 0, seed = 7 })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = {
    { { { 1 }, { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 }, { 1 } } },
    { { { 1 }, { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 }, { 1 } } },
  } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "2,4,4,1")
  local zeros = 0
  for batch = 1, 2 do
    for row = 1, 4 do
      for column = 1, 4 do
        if values:totable()[batch][row][column][1] == 0 then
          zeros = zeros + 1
        end
      end
    end
  end
  assert_eq(zeros, 8)
  assert_true(tfa.image.RandomCutout == tfa.image.random_cutout)
  session:close()
end)

test("adjust_hue rotates normalized hue values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "hue_input")
  local identity = tfa.image.adjust_hue(graph, input, 0, "hue_identity")
  local rotated = tfa.image.adjust_hue(graph, input, 1 / 3, "hue_rotated")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { { { 1, 0, 0 } } } } },
    { identity, rotated })
  local original = values[1]:totable()[1][1][1]
  local changed = values[2]:totable()[1][1][1]
  near(original[1], 1, 0, "hue identity red")
  near(original[2], 0, 0, "hue identity green")
  near(changed[1], 0, 1e-6, "hue rotation red")
  near(changed[2], 1, 1e-6, "hue rotation green")
  near(changed[3], 0, 1e-6, "hue rotation blue")
  assert_true(tfa.image.AdjustHue == tfa.image.adjust_hue)
  session:close()
end)

test("sparsemax produces sparse probability rows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3 }, "sparsemax_input")
  local layer = tfa.layers.sparsemax(graph, input,
    { input_shape = { 2, 3 }, name = "sparsemax" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = {
    { -1, 0, 1 },
    { -5, 1, 2 },
  } }, { layer.output })[1]:totable()
  local expected = {
    { 0, 0, 1 },
    { 0, 0, 1 },
  }
  for row = 1, 2 do
    local total = 0
    for column = 1, 3 do
      near(values[row][column], expected[row][column], 1e-6,
        "sparsemax " .. row .. "," .. column)
      total = total + values[row][column]
    end
    near(total, 1, 1e-6, "sparsemax row sum")
  end
  assert_true(tfa.layers.Sparsemax == tfa.layers.sparsemax)
  session:close()
end)

test("adaptive average pooling reduces equal spatial bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "adaptive_avg_input")
  local output = tfa.layers.adaptive_average_pooling_2d(graph, input, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "adaptive_avg" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)[1]
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "2,2,1")
  near(values[1][1][1], 3.5, 1e-6, "adaptive average top-left")
  near(values[1][2][1], 5.5, 1e-6, "adaptive average top-right")
  near(values[2][1][1], 11.5, 1e-6, "adaptive average bottom-left")
  near(values[2][2][1], 13.5, 1e-6, "adaptive average bottom-right")
  assert_true(tfa.layers.AdaptiveAveragePooling2D ==
    tfa.layers.adaptive_average_pooling_2d)
end)

test("adaptive max pooling reduces equal spatial bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "adaptive_max_input")
  local output = tfa.layers.adaptive_max_pooling_2d(graph, input, { 2, 2 },
    { input_shape = { 1, 4, 4, 1 }, name = "adaptive_max" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)[1]
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "2,2,1")
  near(values[1][1][1], 6, 1e-6, "adaptive max top-left")
  near(values[1][2][1], 8, 1e-6, "adaptive max top-right")
  near(values[2][1][1], 14, 1e-6, "adaptive max bottom-left")
  near(values[2][2][1], 16, 1e-6, "adaptive max bottom-right")
  assert_true(tfa.layers.AdaptiveMaxPooling2D ==
    tfa.layers.adaptive_max_pooling_2d)
end)

test("blend interpolates and extrapolates pixel values", function()
  local graph = tf.Graph.new()
  local first = tf.placeholder(graph, "float32", { 1, 1, 1, 1 },
    "blend_first")
  local second = tf.placeholder(graph, "float32", { 1, 1, 1, 1 },
    "blend_second")
  local half = tfa.image.blend(graph, first, second, 0.5, "blend_half")
  local double = tfa.image.blend(graph, first, second, 2, "blend_double")
  local original = tfa.image.blend(graph, first, second, 0, "blend_first_only")
  local other = tfa.image.blend(graph, first, second, 1, "blend_second_only")
  local session = tf.Session.new(graph)
  local values = session:run({ [first] = { { { { 10 } } } },
    [second] = { { { { 20 } } } } }, { half, double, original, other })
  local function scalar(tensor)
    return tensor:totable()[1][1][1][1]
  end
  near(scalar(values[1]), 15, 1e-6, "blend half")
  near(scalar(values[2]), 30, 1e-6, "blend double")
  near(scalar(values[3]), 10, 1e-6, "blend first")
  near(scalar(values[4]), 20, 1e-6, "blend second")
  assert_true(tfa.image.Blend == tfa.image.blend)
  session:close()
end)

test("AdamW decouples weight decay from the adaptive update", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "adamw_weight",
    { dtype = "float32" })
  local zero = tf.constant(graph, { { 0 } }, "adamw_zero", "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, zero,
    "adamw_weighted", "float32"), { 0, 1 }, "adamw_loss", "float32")
  local targets, gradients, state = tfa.optimizers.AdamW(graph, loss,
    { weight }, { learning_rate = 0.1, weight_decay = 0.1, name = "adamw" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.99, 1e-6,
    "AdamW decay")
  session:close()
end)

test("SGDW applies decoupled weight decay", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "sgdw_weight",
    { dtype = "float32" })
  local zero = tf.constant(graph, { { 0 } }, "sgdw_zero", "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, zero,
    "sgdw_weighted", "float32"), { 0, 1 }, "sgdw_loss", "float32")
  local targets, gradients, state = tfa.optimizers.SGDW(graph, loss,
    { weight }, { learning_rate = 0.1, weight_decay = 0.1, name = "sgdw" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.99, 1e-6,
    "SGDW decay")
  assert_true(state.learning_rate ~= nil)
  session:close()
end)

test("geometric mean matches the product root", function()
  local graph = tf.Graph.new()
  local values = tf.placeholder(graph, "float32", { 5 }, "geometric_input")
  local metric = tfa.metrics.geometric_mean(graph, values,
    { name = "geometric_mean" })
  local value = run(graph, { [values] = { 1, 3, 5, 7, 9 } }, metric)
  near(value, 3.9362833, 1e-6, "geometric mean")
  assert_true(tfa.metrics.GeometricMean == tfa.metrics.geometric_mean)
end)

test("harmonic mean matches the reciprocal mean", function()
  local graph = tf.Graph.new()
  local values = tf.placeholder(graph, "float32", { 3 }, "harmonic_input")
  local metric = tfa.metrics.harmonic_mean(graph, values,
    { name = "harmonic_mean" })
  local value = run(graph, { [values] = { 1, 4, 4 } }, metric)
  near(value, 2, 1e-6, "harmonic mean")
  assert_true(tfa.metrics.HarmonicMean == tfa.metrics.harmonic_mean)
end)

test("precision supports class-id selection", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "class_prec_labels")
  local predictions = tf.placeholder(graph, "float32", { 3, 3 },
    "class_prec_predictions")
  local metric = tfa.metrics.precision(graph, predictions, labels,
    { class_id = 1, name = "class_precision" })
  local value = run(graph, {
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 1, 0 } },
    [predictions] = { { 0.9, 0.1, 0 }, { 0.2, 0.8, 0 }, { 0.7, 0.2, 0.1 } },
  }, metric)
  near(value, 1, 1e-6, "class-id precision")
end)

test("recall supports class-id selection", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "class_rec_labels")
  local predictions = tf.placeholder(graph, "float32", { 3, 3 },
    "class_rec_predictions")
  local metric = tfa.metrics.recall(graph, predictions, labels,
    { class_id = 1, name = "class_recall" })
  local value = run(graph, {
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 1, 0 } },
    [predictions] = { { 0.9, 0.1, 0 }, { 0.2, 0.8, 0 }, { 0.7, 0.2, 0.1 } },
  }, metric)
  near(value, 0.5, 1e-6, "class-id recall")
end)

test("f1_score supports class-id selection", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3, 3 }, "class_f1_labels")
  local predictions = tf.placeholder(graph, "float32", { 3, 3 },
    "class_f1_predictions")
  local metric = tfa.metrics.f1_score(graph, predictions, labels,
    { class_id = 1, name = "class_f1" })
  local value = run(graph, {
    [labels] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 1, 0 } },
    [predictions] = { { 0.9, 0.1, 0 }, { 0.2, 0.8, 0 }, { 0.7, 0.2, 0.1 } },
  }, metric)
  near(value, 2 / 3, 1e-6, "class-id F1")
end)

test("adaptive average pooling 1D reduces equal length bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 1 },
    "adaptive_avg_1d_input")
  local output = tfa.layers.adaptive_average_pooling_1d(graph, input, 2,
    { input_shape = { 1, 4, 1 }, name = "adaptive_avg_1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 } } } },
    output)[1]
  assert_eq(#values, 2)
  near(values[1][1], 1.5, 1e-6, "adaptive average 1D first")
  near(values[2][1], 3.5, 1e-6, "adaptive average 1D second")
  assert_true(tfa.layers.AdaptiveAveragePooling1D ==
    tfa.layers.adaptive_average_pooling_1d)
end)

test("adaptive max pooling 1D reduces equal length bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 1 },
    "adaptive_max_1d_input")
  local output = tfa.layers.adaptive_max_pooling_1d(graph, input, 2,
    { input_shape = { 1, 4, 1 }, name = "adaptive_max_1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 } } } },
    output)[1]
  assert_eq(#values, 2)
  near(values[1][1], 2, 1e-6, "adaptive max 1D first")
  near(values[2][1], 4, 1e-6, "adaptive max 1D second")
  assert_true(tfa.layers.AdaptiveMaxPooling1D ==
    tfa.layers.adaptive_max_pooling_1d)
end)

test("adjust_hsv_in_yiq applies the YIQ color matrix", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "hsv_yiq_input")
  local grayscale = tfa.image.adjust_hsv_in_yiq(graph, input, 0, 0, 1,
    { name = "hsv_yiq_gray" })
  local identity = tfa.image.adjust_hsv_in_yiq(graph, input, 0, 1, 1,
    { name = "hsv_yiq_identity" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { { { 0.2, 0.4, 0.8 } } } } },
    { grayscale, identity })
  local luminance = 0.299 * 0.2 + 0.587 * 0.4 + 0.114 * 0.8
  local gray = values[1]:totable()[1][1][1]
  local original = values[2]:totable()[1][1][1]
  for channel = 1, 3 do
    near(gray[channel], luminance, 1e-6, "HSV YIQ grayscale")
  end
  near(original[1], 0.2, 1e-6, "HSV YIQ identity red")
  near(original[2], 0.4, 1e-6, "HSV YIQ identity green")
  near(original[3], 0.8, 1e-6, "HSV YIQ identity blue")
  assert_true(tfa.image.AdjustHSVInYIQ == tfa.image.adjust_hsv_in_yiq)
  session:close()
end)

test("compose_transforms multiplies transform rows", function()
  local graph = tf.Graph.new()
  local composed = tfa.image.compose_transforms(graph, {
    { 1, 0, -1, 0, 1, 0, 0, 0 },
    { 1, 0, -1, 0, 1, 0, 0, 0 },
  }, { name = "compose" })
  local values = run(graph, {}, composed)
  near(values[1][1], 1, 1e-6, "composed identity a")
  near(values[1][2], 0, 1e-6, "composed identity b")
  near(values[1][3], -2, 1e-6, "composed translation")
  near(values[1][5], 1, 1e-6, "composed identity d")
  assert_true(tfa.image.ComposeTransforms == tfa.image.compose_transforms)
end)

test("angles_to_projective_transforms matches the rotation matrix", function()
  local graph = tf.Graph.new()
  local identity = tfa.image.angles_to_projective_transforms(graph, 0, 2, 2,
    { name = "angles_identity" })
  local quarter = tfa.image.angles_to_projective_transforms(graph, math.pi / 2,
    2, 2, { name = "angles_quarter" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { identity, quarter })
  local identity_row = values[1]:totable()[1]
  local quarter_row = values[2]:totable()[1]
  near(identity_row[1], 1, 1e-6, "angle identity a")
  near(identity_row[3], 0, 1e-6, "angle identity offset")
  near(quarter_row[1], 0, 1e-6, "quarter cosine")
  near(quarter_row[2], -1, 1e-6, "quarter negative sine")
  near(quarter_row[3], 1, 1e-6, "quarter x offset")
  assert_eq(table.concat(values[2]:shape(), ","), "1,8")
  assert_true(tfa.image.AnglesToProjectiveTransforms ==
    tfa.image.angles_to_projective_transforms)
  session:close()
end)

test("lifted structured loss matches the reference value", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 4 }, "lifted_labels")
  local embeddings = tf.placeholder(graph, "float32", { 4, 2 },
    "lifted_embeddings")
  local loss = tfa.losses.lifted(graph, labels, embeddings,
    { name = "lifted_loss" })
  local value = run(graph, {
    [labels] = { 0, 0, 1, 1 },
    [embeddings] = { { 1, 0 }, { 1, 1 }, { 0, 1 }, { 0, 2 } },
  }, loss)
  near(value, 1.9212109, 1e-6, "lifted structured loss")
  assert_true(tfa.losses.LiftedStructLoss == tfa.losses.lifted)
  assert_true(tfa.losses.lifted_struct_loss == tfa.losses.lifted)
end)

test("weighted kappa loss matches the TFA example", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4, 4 }, "kappa_labels")
  local predictions = tf.placeholder(graph, "float32", { 4, 4 },
    "kappa_predictions")
  local loss = tfa.losses.weighted_kappa(graph, labels, predictions,
    { num_classes = 4, name = "kappa_loss" })
  local value = run(graph, {
    [labels] = {
      { 0, 0, 1, 0 }, { 0, 1, 0, 0 }, { 1, 0, 0, 0 }, { 0, 0, 0, 1 },
    },
    [predictions] = {
      { 0.1, 0.2, 0.6, 0.1 }, { 0.1, 0.5, 0.3, 0.1 },
      { 0.8, 0.05, 0.05, 0.1 }, { 0.01, 0.09, 0.1, 0.8 },
    },
  }, loss)
  near(value, -1.1611925, 1e-6, "weighted kappa loss")
  assert_true(tfa.losses.WeightedKappaLoss == tfa.losses.weighted_kappa)
end)

test("sparsemax loss matches support and non-support cases", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 2, 3 },
    "sparsemax_loss_logits")
  local labels = tf.placeholder(graph, "float32", { 2, 3 },
    "sparsemax_loss_labels")
  local loss = tfa.losses.sparsemax(graph, logits, labels,
    { reduction = "none", name = "sparsemax_loss" })
  local values = run(graph, {
    [logits] = { { -1, 0, 1 }, { -5, 1, 2 } },
    [labels] = { { 0, 0, 1 }, { 1, 0, 0 } },
  }, loss)
  near(values[1], 0, 1e-6, "sparsemax support loss")
  near(values[2], 7, 1e-6, "sparsemax non-support loss")
  assert_true(tfa.losses.SparsemaxLoss == tfa.losses.sparsemax)
  assert_true(tfa.losses.sparsemax_loss == tfa.losses.sparsemax)
end)

test("adjust_gamma applies gain and power correction", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 1 },
    "gamma_input")
  local squared = tfa.image.adjust_gamma(graph, input, 2, 1, "gamma_square")
  local gained = tfa.image.adjust_gamma(graph, input, 0.5, 2, "gamma_gain")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { { { 0.5 } } } } },
    { squared, gained })
  local function scalar(tensor)
    return tensor:totable()[1][1][1][1]
  end
  near(scalar(values[1]), 0.25, 1e-6, "gamma square")
  near(scalar(values[2]), 2 * math.sqrt(0.5), 1e-6, "gamma gain")
  assert_true(tfa.image.AdjustGamma == tfa.image.adjust_gamma)
  session:close()
end)

test("adjust_contrast scales around the channel mean", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "contrast_input")
  local output = tfa.image.adjust_contrast(graph, input, 2, "contrast")
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  near(values[1][1][1], -0.5, 1e-6, "contrast top-left")
  near(values[1][2][1], 1.5, 1e-6, "contrast top-right")
  near(values[2][1][1], 3.5, 1e-6, "contrast bottom-left")
  near(values[2][2][1], 5.5, 1e-6, "contrast bottom-right")
  assert_true(tfa.image.AdjustContrast == tfa.image.adjust_contrast)
end)

test("adaptive average pooling 3D reduces equal spatial bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "adaptive_avg_3d_input")
  local output = tfa.layers.adaptive_average_pooling_3d(graph, input,
    { 1, 1, 1 }, { input_shape = { 1, 2, 2, 2, 1 }, name = "adaptive_avg_3d" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    { { { 5 }, { 6 } }, { { 7 }, { 8 } } },
  } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,1,1")
  near(values:totable()[1][1][1][1][1], 4.5, 1e-6,
    "adaptive average 3D")
  assert_true(tfa.layers.AdaptiveAveragePooling3D ==
    tfa.layers.adaptive_average_pooling_3d)
  session:close()
end)

test("adaptive max pooling 3D reduces equal spatial bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "adaptive_max_3d_input")
  local output = tfa.layers.adaptive_max_pooling_3d(graph, input, 1,
    { input_shape = { 1, 2, 2, 2, 1 }, name = "adaptive_max_3d" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { { 1 }, { 2 } }, { { 3 }, { 4 } } },
    { { { 5 }, { 6 } }, { { 7 }, { 8 } } },
  } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,1,1")
  near(values:totable()[1][1][1][1][1], 8, 1e-6, "adaptive max 3D")
  assert_true(tfa.layers.AdaptiveMaxPooling3D ==
    tfa.layers.adaptive_max_pooling_3d)
  session:close()
end)

test("NetVLAD aggregates frames into a normalized descriptor", function()
  local graph = tf.Graph.new()
  local frames = tf.placeholder(graph, "float32", { 1, 2, 2 }, "netvlad_frames")
  local layer = tfa.layers.netvlad(graph, frames, 2,
    { input_shape = { 1, 2, 2 }, name = "netvlad" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local output = session:run({ [frames] = { { { 1, 2 }, { 3, 4 } } } },
    { layer.output })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4")
  local values = output:totable()[1]
  local square_sum = 0
  for index = 1, 4 do
    assert_true(values[index] == values[index], "NetVLAD produced NaN")
    square_sum = square_sum + values[index] * values[index]
  end
  near(math.sqrt(square_sum), 1, 1e-5, "NetVLAD L2 norm")
  assert_eq(#layer.variables, 3)
  assert_true(tfa.layers.NetVLAD == tfa.layers.netvlad)
  session:close()
end)

test("MaxUnpooling2D scatters pooled values to argmax positions", function()
  local graph = tf.Graph.new()
  local updates = tf.placeholder(graph, "float32", { 1, 1, 1, 1 },
    "unpool_updates")
  local mask = tf.placeholder(graph, "int32", { 1, 1, 1, 1 }, "unpool_mask")
  local output = tfa.layers.max_unpooling_2d(graph, updates, mask,
    { name = "unpool", pool_size = { 2, 2 }, strides = { 2, 2 } })
  local session = tf.Session.new(graph)
  local values = session:run({ [updates] = { { { { 4 } } } },
    [mask] = { { { { 3 } } } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2,1")
  near(values:totable()[1][1][1][1], 0, 0, "unpool top-left")
  near(values:totable()[1][2][2][1], 4, 0, "unpool bottom-right")
  assert_true(tfa.layers.MaxUnpooling2D == tfa.layers.max_unpooling_2d)
  session:close()
end)

test("Snake layer exposes a trainable frequency", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3 }, "snake_layer_input")
  local layer = tfa.layers.snake(graph, input, { name = "snake_layer" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local values = session:run({ [input] = { -1, 0, 1 } }, { layer.output })[1]
    :totable()
  near(values[1], -0.29192656, 1e-6, "snake layer negative")
  near(values[2], 0, 1e-6, "snake layer zero")
  near(values[3], 1.7080734, 1e-6, "snake layer positive")
  assert_eq(#layer.variables, 1)
  assert_true(tfa.layers.Snake == tfa.layers.snake)
  session:close()
end)

test("rgb_to_hsv converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 3, 3 },
    "rgb_hsv_input")
  local output = tfa.image.rgb_to_hsv(graph, input, "rgb_hsv")
  local values = run(graph, { [input] = { {
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
  } } }, output)[1][1]
  near(values[1][1], 0, 1e-6, "red hue")
  near(values[1][2], 1, 1e-6, "red saturation")
  near(values[1][3], 1, 1e-6, "red value")
  near(values[2][1], 1 / 3, 1e-6, "green hue")
  near(values[3][1], 2 / 3, 1e-6, "blue hue")
  assert_true(tfa.image.RGBToHSV == tfa.image.rgb_to_hsv)
end)

test("hsv_to_rgb converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 3, 3 },
    "hsv_rgb_input")
  local output = tfa.image.hsv_to_rgb(graph, input, "hsv_rgb")
  local values = run(graph, { [input] = { {
    { { 0, 1, 1 }, { 1 / 3, 1, 1 }, { 2 / 3, 1, 1 } },
  } } }, output)[1][1]
  near(values[1][1], 1, 1e-6, "red channel")
  near(values[1][2], 0, 1e-6, "red green")
  near(values[2][2], 1, 1e-6, "green channel")
  near(values[3][3], 1, 1e-6, "blue channel")
  assert_true(tfa.image.HSVToRGB == tfa.image.hsv_to_rgb)
end)

test("rgb_to_grayscale uses luminance weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "rgb_gray_input")
  local output = tfa.image.rgb_to_grayscale(graph, input, "rgb_gray")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
  assert_eq(#values[1][1], 1)
  near(values[1][1][1], 0.2989, 1e-6, "red luminance")
  assert_true(tfa.image.RGBToGrayscale == tfa.image.rgb_to_grayscale)
end)

test("grayscale_to_rgb replicates the channel", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 1 },
    "gray_rgb_input")
  local output = tfa.image.grayscale_to_rgb(graph, input, "gray_rgb")
  local values = run(graph, { [input] = { { { { 0.4 } } } } }, output)[1]
  assert_eq(#values[1][1], 3)
  near(values[1][1][1], 0.4, 1e-6, "gray red")
  near(values[1][1][2], 0.4, 1e-6, "gray green")
  near(values[1][1][3], 0.4, 1e-6, "gray blue")
  assert_true(tfa.image.GrayscaleToRGB == tfa.image.grayscale_to_rgb)
end)

test("dense_image_warp identity flow preserves the image", function()
  local graph = tf.Graph.new()
  local image = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "warp_image")
  local flow = tf.placeholder(graph, "float32", { 1, 3, 3, 2 }, "warp_flow")
  local output = tfa.image.dense_image_warp(graph, image, flow,
    { name = "dense_warp" })
  local zero_flow = {
    { { 0, 0 }, { 0, 0 }, { 0, 0 } },
    { { 0, 0 }, { 0, 0 }, { 0, 0 } },
    { { 0, 0 }, { 0, 0 }, { 0, 0 } },
  }
  local values = run(graph, {
    [image] = { {
      { { 1 }, { 2 }, { 3 } },
      { { 4 }, { 5 }, { 6 } },
      { { 7 }, { 8 }, { 9 } },
    } },
    [flow] = { zero_flow },
  }, output)[1]
  near(values[1][1][1], 1, 1e-6, "warp top-left")
  near(values[2][2][1], 5, 1e-6, "warp center")
  near(values[3][3][1], 9, 1e-6, "warp bottom-right")
  assert_true(tfa.image.DenseImageWarp == tfa.image.dense_image_warp)
end)

test("translations_to_projective_transforms builds offset rows", function()
  local graph = tf.Graph.new()
  local output = tfa.image.translations_to_projective_transforms(graph,
    { 1, 2 }, { name = "translations" })
  local values = run(graph, {}, output)
  near(values[1][1], 1, 1e-6, "translation identity a")
  near(values[1][3], -1, 1e-6, "translation x offset")
  near(values[1][6], -2, 1e-6, "translation y offset")
  assert_true(tfa.image.TranslationsToProjectiveTransforms ==
    tfa.image.translations_to_projective_transforms)
end)

test("flat_transforms_to_matrices appends the homogeneous coordinate", function()
  local graph = tf.Graph.new()
  local output = tfa.image.flat_transforms_to_matrices(graph,
    { 1, 0, 2, 0, 1, 3, 0, 0 }, { name = "flat_to_matrices" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,3")
  near(values:totable()[1][1][1], 1, 1e-6, "matrix a")
  near(values:totable()[1][1][3], 2, 1e-6, "matrix x offset")
  near(values:totable()[1][2][3], 3, 1e-6, "matrix y offset")
  near(values:totable()[1][3][3], 1, 1e-6, "matrix homogeneous")
  assert_true(tfa.image.FlatTransformsToMatrices ==
    tfa.image.flat_transforms_to_matrices)
  session:close()
end)

test("matrices_to_flat_transforms divides by the homogeneous entry", function()
  local graph = tf.Graph.new()
  local output = tfa.image.matrices_to_flat_transforms(graph,
    { { 1, 0, 2 }, { 0, 1, 3 }, { 0, 0, 1 } },
    { name = "matrices_to_flat" })
  local values = run(graph, {}, output)
  near(values[1][1], 1, 1e-6, "flat identity a")
  near(values[1][3], 2, 1e-6, "flat x offset")
  near(values[1][6], 3, 1e-6, "flat y offset")
  assert_true(tfa.image.MatricesToFlatTransforms ==
    tfa.image.matrices_to_flat_transforms)
end)

test("shear_x shifts rows horizontally", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "shear_x_input")
  local output = tfa.image.shear_x(graph, input, 1, { name = "shear_x" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  near(values[1][1][1], 1, 1e-6, "shear x first a")
  near(values[1][2][1], 2, 1e-6, "shear x first b")
  near(values[2][1][1], 4, 1e-6, "shear x second a")
  near(values[2][2][1], 0, 1e-6, "shear x fill")
  assert_true(tfa.image.ShearX == tfa.image.shear_x)
end)

test("shear_y shifts columns vertically", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "shear_y_input")
  local output = tfa.image.shear_y(graph, input, 1, { name = "shear_y" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  near(values[1][1][1], 1, 1e-6, "shear y first a")
  near(values[1][2][1], 4, 1e-6, "shear y first b")
  near(values[2][1][1], 3, 1e-6, "shear y second a")
  near(values[2][2][1], 0, 1e-6, "shear y fill")
  assert_true(tfa.image.ShearY == tfa.image.shear_y)
end)

test("random_brightness applies one shared delta", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 3 },
    "rand_bright_input")
  local zero = tfa.image.random_brightness(graph, input, 0,
    { name = "rand_bright_zero" })
  local random = tfa.image.random_brightness(graph, input, 0.5,
    { name = "rand_bright_random", seed = 7 })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1, 1, 1 }, { 1, 1, 1 } },
    { { 1, 1, 1 }, { 1, 1, 1 } },
  } } }, { zero, random })
  near(values[1]:totable()[1][1][1][1], 1, 1e-6, "zero brightness")
  local first = values[2]:totable()[1][1][1][1]
  local last = values[2]:totable()[1][2][2][1]
  near(first, last, 1e-6, "brightness shared delta")
  assert_true(first >= 0.5 - 1e-6 and first <= 1.5 + 1e-6,
    "brightness delta out of bounds")
  assert_true(tfa.image.RandomBrightness == tfa.image.random_brightness)
  session:close()
end)

test("random_contrast applies a bounded contrast factor", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "rand_contrast_input")
  local output = tfa.image.random_contrast(graph, input, 2, 2,
    { name = "rand_contrast" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  near(values[1][1][1], -0.5, 1e-6, "random contrast top-left")
  near(values[2][2][1], 5.5, 1e-6, "random contrast bottom-right")
  assert_true(tfa.image.RandomContrast == tfa.image.random_contrast)
end)

test("random_saturation applies a bounded saturation factor", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "rand_sat_input")
  local zero = tfa.image.random_saturation(graph, input, 0, 0,
    { name = "rand_sat_zero" })
  local one = tfa.image.random_saturation(graph, input, 1, 1,
    { name = "rand_sat_one" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { { { { 1, 0, 0 } } } } },
    { zero, one })
  local gray = values[1]:totable()[1][1][1]
  local original = values[2]:totable()[1][1][1]
  for channel = 1, 3 do
    near(gray[channel], 1, 1e-6, "random saturation zero")
  end
  near(original[1], 1, 1e-6, "random saturation identity red")
  near(original[2], 0, 1e-6, "random saturation identity green")
  assert_true(tfa.image.RandomSaturation == tfa.image.random_saturation)
  session:close()
end)

test("random_hue applies a bounded hue delta", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "rand_hue_input")
  local output = tfa.image.random_hue(graph, input, 0,
    { name = "rand_hue" })
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 1, 1e-6, "random hue red")
  near(values[2], 0, 1e-6, "random hue green")
  near(values[3], 0, 1e-6, "random hue blue")
  assert_true(tfa.image.RandomHue == tfa.image.random_hue)
end)

test("random_crop returns a valid crop", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 3 },
    "rand_crop_input")
  local output = tfa.image.random_crop(graph, input, { 2, 2 },
    { name = "rand_crop", seed = 4 })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1, 1, 1 }, { 2, 2, 2 } },
    { { 3, 3, 3 }, { 4, 4, 4 } },
  } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2,3")
  near(values:totable()[1][1][1][1], 1, 1e-6, "random crop first")
  near(values:totable()[1][2][2][1], 4, 1e-6, "random crop last")
  assert_true(tfa.image.RandomCrop == tfa.image.random_crop)
  session:close()
end)

test("GELU layer matches the activation function", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3 }, "gelu_layer_input")
  local output = tfa.layers.gelu(graph, input, { name = "gelu_layer" })
  local expected = tfa.activations.gelu(graph, input, "gelu_reference")
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { -1, 0, 1 } },
    { output, expected })
  for index = 1, 3 do
    near(values[1]:totable()[index], values[2]:totable()[index], 1e-6,
      "GELU layer value " .. index)
  end
  near(values[1]:totable()[2], 0, 1e-6, "GELU zero")
  assert_true(tfa.layers.GELU == tfa.layers.gelu)
  session:close()
end)

test("spatial pyramid pooling concatenates adaptive bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "spp_input")
  local output = tfa.layers.spatial_pyramid_pooling_2d(graph, input, { 1, 2 },
    { name = "spp" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)[1]
  assert_eq(#values, 5)
  near(values[1][1], 8.5, 1e-6, "SPP global average")
  near(values[2][1], 3.5, 1e-6, "SPP first 2x2 bin")
  near(values[5][1], 13.5, 1e-6, "SPP last 2x2 bin")
  assert_true(tfa.layers.SpatialPyramidPooling2D ==
    tfa.layers.spatial_pyramid_pooling_2d)
end)

test("TQDMProgressBar tracks epochs without external dependencies", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "tqdm_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local callback = tfa.callbacks.TQDMProgressBar(
    { show_epoch_progress = false, show_overall_progress = false })
  callback.on_train_begin({ epochs = 2, steps = 3 })
  callback.on_epoch_begin(0)
  callback.on_batch_end(0, { loss = 1 })
  callback.on_batch_end(1, { loss = 0.5 })
  callback.on_epoch_end(0, { loss = 0.5 })
  callback.on_epoch_begin(1)
  callback.on_batch_end(0, { loss = 0.25 })
  callback.on_epoch_end(1, { loss = 0.25 })
  callback.on_train_end()
  assert_eq(callback.steps_so_far, 1)
  assert_eq(callback.last_message, "1/3 - loss: 0.2500")
  assert_eq(callback.current_epoch, 1)
  session:close()
end)

test("resize_bicubic resizes rank-4 images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "bicubic_input")
  local output = tfa.image.resize_bicubic(graph, input, 2, 2,
    "bicubic", { half_pixel_centers = false })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2,1")
  near(values:totable()[1][1][1][1], 1, 1e-6, "bicubic top-left")
  near(values:totable()[1][2][2][1], 11, 1e-6, "bicubic bottom-right")
  assert_true(tfa.image.ResizeBicubic == tfa.image.resize_bicubic)
  session:close()
end)

test("crop_and_resize samples normalized boxes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "crop_resize_input")
  local output = tfa.image.crop_and_resize(graph, input,
    { { 0, 0, 1, 1 } }, { 0 }, { 2, 2 }, { name = "crop_resize" })
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2,1")
  near(values:totable()[1][1][1][1], 1, 1e-6, "crop resize top-left")
  near(values:totable()[1][2][2][1], 16, 1e-6, "crop resize bottom-right")
  assert_true(tfa.image.CropAndResize == tfa.image.crop_and_resize)
  session:close()
end)

test("ESN unrolls a fixed reservoir with scaled recurrent weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3, 2 }, "esn_input")
  local layer = tfa.layers.esn(graph, input, 4,
    { input_shape = { 2, 3, 2 }, connectivity = 0.5, return_sequences = true,
      name = "esn" })
  local final_layer = tfa.layers.esn(graph, input, 4,
    { input_shape = { 2, 3, 2 }, connectivity = 0.5, return_sequences = false,
      name = "esn_final" })
  local initializers = {}
  for _, set in ipairs({ layer.initializers, final_layer.initializers }) do
    for _, initializer in ipairs(set) do
      initializers[#initializers + 1] = initializer
    end
  end
  local session = tf.Session.new(graph)
  session:run({}, {}, initializers)
  local values = session:run({ [input] = {
    { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { { 0, 1 }, { 2, 3 }, { 4, 5 } },
  } }, { layer.output, final_layer.output, layer.recurrent_kernel.read })
  assert_eq(table.concat(values[1]:shape(), ","), "2,3,4")
  assert_eq(table.concat(values[2]:shape(), ","), "2,4")
  local recurrent = values[3]:totable()
  local norm_squared = 0
  for row = 1, 4 do
    for column = 1, 4 do
      norm_squared = norm_squared + recurrent[row][column] * recurrent[row][column]
    end
  end
  near(math.sqrt(norm_squared), 0.9, 1e-5, "ESN spectral scaling")
  assert_true(tfa.layers.ESN == tfa.layers.esn)
  session:close()
end)

test("pad_to_bounding_box places the image at an offset", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "pad_box_input")
  local output = tfa.image.pad_to_bounding_box(graph, input, 1, 1, 4, 4,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_box" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  assert_eq(#values, 4)
  near(values[2][2][1], 1, 1e-6, "pad box top-left")
  near(values[3][3][1], 4, 1e-6, "pad box bottom-right")
  near(values[1][1][1], 0, 1e-6, "pad box border")
  assert_true(tfa.image.PadToBoundingBox == tfa.image.pad_to_bounding_box)
end)

test("crop_to_bounding_box extracts a rectangle", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "crop_box_input")
  local output = tfa.image.crop_to_bounding_box(graph, input, 1, 1, 2, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "crop_box" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)[1]
  near(values[1][1][1], 6, 1e-6, "crop box top-left")
  near(values[2][2][1], 11, 1e-6, "crop box bottom-right")
  assert_true(tfa.image.CropToBoundingBox == tfa.image.crop_to_bounding_box)
end)

test("resize_with_pad preserves aspect ratio and pads", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "resize_pad_input")
  local output = tfa.image.resize_with_pad(graph, input, 6, 4,
    { input_shape = { 1, 2, 2, 1 }, name = "resize_pad" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)[1]
  assert_eq(#values, 6)
  near(values[1][1][1], 0, 1e-6, "resize pad corner")
  near(values[2][2][1], 1.25, 1e-6, "resize pad top-left")
  near(values[5][4][1], 4, 1e-6, "resize pad bottom-right")
  assert_true(tfa.image.ResizeWithPad == tfa.image.resize_with_pad)
end)

test("central_crop extracts the centered fraction", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "central_crop_input")
  local output = tfa.image.central_crop(graph, input, 0.5,
    { input_shape = { 1, 4, 4, 1 }, name = "central_crop" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)[1]
  near(values[1][1][1], 6, 1e-6, "central crop top-left")
  near(values[2][2][1], 11, 1e-6, "central crop bottom-right")
  assert_true(tfa.image.CentralCrop == tfa.image.central_crop)
end)

test("multi_head_attention produces normalized attention", function()
  local graph = tf.Graph.new()
  local query = tf.placeholder(graph, "float32", { 1, 2, 2 }, "mha_query")
  local key = tf.placeholder(graph, "float32", { 1, 2, 2 }, "mha_key")
  local value = tf.placeholder(graph, "float32", { 1, 2, 2 }, "mha_value")
  local layer = tfa.layers.multi_head_attention(graph, query, key, value,
    { query_shape = { 1, 2, 2 }, key_shape = { 1, 2, 2 },
      value_shape = { 1, 2, 2 }, num_heads = 1, name = "mha" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { unpack(layer.initializers) })
  local values = session:run({
    [query] = { { { 1, 2 }, { 3, 4 } } },
    [key] = { { { 1, 2 }, { 3, 4 } } },
    [value] = { { { 1, 2 }, { 3, 4 } } },
  }, { layer.output, layer.attention })
  assert_eq(table.concat(values[1]:shape(), ","), "1,2,2")
  assert_eq(table.concat(values[2]:shape(), ","), "1,1,2,2")
  local attention = values[2]:totable()[1][1][1]
  near(attention[1] + attention[2], 1, 1e-6, "attention row sum")
  assert_eq(#layer.variables, 8)
  assert_true(tfa.layers.MultiHeadAttention ==
    tfa.layers.multi_head_attention)
  session:close()
end)

test("rms_normalization scales by the root mean square", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "rms_input")
  local layer = tfa.layers.rms_normalization(graph, input, { name = "rms" })
  local values = run(graph, { [input] = { { 1, 3 } } }, layer.output)[1]
  near(values[1], 1 / math.sqrt(5), 1e-6, "RMS first")
  near(values[2], 3 / math.sqrt(5), 1e-6, "RMS second")
  assert_true(tfa.layers.RMSNormalization == tfa.layers.rms_normalization)
end)

test("unit_normalization produces L2 unit rows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "unit_input")
  local layer = tfa.layers.unit_normalization(graph, input,
    { name = "unit" })
  local values = run(graph, { [input] = { { 1, 3 } } }, layer.output)[1]
  near(values[1], 1 / math.sqrt(10), 1e-6, "unit first")
  near(values[2], 3 / math.sqrt(10), 1e-6, "unit second")
  near(values[1] * values[1] + values[2] * values[2], 1, 1e-6, "unit norm")
  assert_true(tfa.layers.UnitNormalization == tfa.layers.unit_normalization)
end)

test("standardize centers and scales rows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "std_input")
  local layer = tfa.layers.standardize(graph, input, { name = "std" })
  local values = run(graph, { [input] = { { 1, 3 } } }, layer.output)[1]
  near(values[1], -1, 1e-6, "standardize first")
  near(values[2], 1, 1e-6, "standardize second")
  assert_true(tfa.layers.Standardize == tfa.layers.standardize)
end)

test("local_response_normalization applies cross-channel scaling", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "lrn_input")
  local layer = tfa.layers.local_response_normalization(graph, input,
    { depth_radius = 1, name = "lrn" })
  local values = run(graph, { [input] = { { { { 1, 1, 1 } } } } },
    layer)[1][1][1]
  near(values[1], 1 / math.sqrt(3), 1e-6, "LRN first")
  near(values[2], 0.5, 1e-6, "LRN middle")
  assert_true(tfa.layers.LocalResponseNormalization ==
    tfa.layers.local_response_normalization)
end)

test("rgb_to_yuv converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "rgb_yuv_input")
  local output = tfa.image.rgb_to_yuv(graph, input, "rgb_yuv")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 0.299, 1e-6, "Y channel")
  near(values[2], -0.14713, 1e-6, "U channel")
  near(values[3], 0.615, 1e-6, "V channel")
  assert_true(tfa.image.RGBToYUV == tfa.image.rgb_to_yuv)
end)

test("yuv_to_rgb reconstructs primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "yuv_rgb_input")
  local output = tfa.image.yuv_to_rgb(graph, input, "yuv_rgb")
  local values = run(graph, { [input] = { { { { 0.299, -0.14713, 0.615 } } } } },
    output)[1][1][1]
  near(values[1], 1, 1e-5, "YUV red")
  near(values[2], 0, 1e-4, "YUV green")
  near(values[3], 0, 1e-4, "YUV blue")
  assert_true(tfa.image.YUVToRGB == tfa.image.yuv_to_rgb)
end)

test("rgb_to_yiq converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "rgb_yiq_input")
  local output = tfa.image.rgb_to_yiq(graph, input, "rgb_yiq")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 0.299, 1e-6, "YIQ Y")
  near(values[2], 0.587, 1e-6, "YIQ I")
  near(values[3], 0.114, 1e-6, "YIQ Q")
  assert_true(tfa.image.RGBToYIQ == tfa.image.rgb_to_yiq)
end)

test("yiq_to_rgb reconstructs primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "yiq_rgb_input")
  local output = tfa.image.yiq_to_rgb(graph, input, "yiq_rgb")
  local values = run(graph, { [input] = { { { { 0.299, 0.587, 0.114 } } } } },
    output)[1][1][1]
  near(values[1], 1, 1e-5, "YIQ red")
  near(values[2], 0, 1e-5, "YIQ green")
  near(values[3], 0, 1e-5, "YIQ blue")
  assert_true(tfa.image.YIQToRGB == tfa.image.yiq_to_rgb)
end)

test("equalize applies a histogram lookup table", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "uint8", { 2, 3, 1 }, "equalize_input")
  local output = tfa.image.equalize(graph, input,
    { bins = 4, input_shape = { 2, 3, 1 }, name = "equalize" })
  local values = run(graph, { [input] = {
    { { 0 }, { 0 }, { 1 } },
    { { 2 }, { 2 }, { 2 } },
  } }, output)
  near(values[1][1][1], 0, 0, "equalize zero")
  near(values[1][3][1], 2, 0, "equalize one")
  near(values[2][1][1], 3, 0, "equalize two")
  assert_true(tfa.image.Equalize == tfa.image.equalize)
end)

test("RectifiedAdam starts with the unrectified Adam update", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "radam_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "radam_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "radam_weighted", "float32"), { 0, 1 }, "radam_loss", "float32")
  local targets, gradients, state = tfa.optimizers.RectifiedAdam(graph, loss,
    { weight }, { learning_rate = 0.1, name = "radam" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.99, 1e-6,
    "RectifiedAdam first step")
  session:close()
end)

test("SGDW supports momentum and Nesterov-compatible velocity", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "sgdw_momentum_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "sgdw_momentum_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "sgdw_momentum_weighted", "float32"), { 0, 1 }, "sgdw_momentum_loss",
    "float32")
  local targets, gradients, state = tfa.optimizers.SGDW(graph, loss,
    { weight }, { learning_rate = 0.1, momentum = 0.9, weight_decay = 0,
      name = "sgdw_momentum" })
  assert_eq(#gradients, 1)
  assert_eq(#state.variables, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.99, 1e-6,
    "SGDW momentum step")
  session:close()
end)

test("ConditionalGradient supports the nuclear norm", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1, 1 }, { 1, 1 } },
    "nuclear_weight", { dtype = "float32" })
  local gradient = tf.constant(graph, { { 1, 0 }, { 0, 0 } },
    "nuclear_gradient", "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "nuclear_weighted", "float32"), { 0, 1 }, "nuclear_loss", "float32")
  local targets = tfa.optimizers.ConditionalGradient(graph, loss, { weight },
    { learning_rate = 0.5, lambda_ = 0.1, ord = "nuclear", name = "nuclear" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  session:run({}, {}, targets)
  local values = session:run({}, { weight.read })[1]:totable()
  near(values[1][1], 0.45, 1e-6, "nuclear top-left")
  near(values[1][2], 0.5, 1e-6, "nuclear top-right")
  near(values[2][1], 0.5, 1e-6, "nuclear bottom-left")
  session:close()
end)

test("Adamax wrapper updates finite variables", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "adamax_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "adamax_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "adamax_weighted", "float32"), { 0, 1 }, "adamax_loss", "float32")
  local targets, gradients, state = tfa.optimizers.Adamax(graph, loss,
    { weight }, { learning_rate = 0.1, name = "adamax" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.9, 1e-6,
    "Adamax step")
  session:close()
end)

test("RMSprop wrapper updates finite variables", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, "rmsprop_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "rmsprop_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    "rmsprop_weighted", "float32"), { 0, 1 }, "rmsprop_loss", "float32")
  local targets, gradients, state = tfa.optimizers.RMSprop(graph, loss,
    { weight }, { learning_rate = 0.1, name = "rmsprop" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer, unpack(state.initializers) })
  session:run({}, {}, targets)
  near(session:run({}, { weight.read })[1]:totable()[1][1], 0.6837722, 1e-6,
    "RMSprop step")
  session:close()
end)

test("binary_accuracy applies the decision threshold", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "binary_acc_predictions")
  local labels = tf.placeholder(graph, "float32", { 3 }, "binary_acc_labels")
  local output = tfa.metrics.binary_accuracy(graph, predictions, labels,
    { name = "binary_acc" })
  local value = run(graph, {
    [predictions] = { 0.9, 0.2, 0.4 },
    [labels] = { 1, 0, 1 },
  }, output)
  near(value, 2 / 3, 1e-6, "binary accuracy")
  assert_true(tfa.metrics.BinaryAccuracy == tfa.metrics.binary_accuracy)
end)

test("categorical_accuracy compares argmax classes", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "categorical_acc_predictions")
  local labels = tf.placeholder(graph, "float32", { 2, 2 },
    "categorical_acc_labels")
  local output = tfa.metrics.categorical_accuracy(graph, predictions, labels,
    { name = "categorical_acc" })
  local value = run(graph, {
    [predictions] = { { 0.8, 0.2 }, { 0.3, 0.7 } },
    [labels] = { { 1, 0 }, { 0, 1 } },
  }, output)
  near(value, 1, 1e-6, "categorical accuracy")
  assert_true(tfa.metrics.CategoricalAccuracy ==
    tfa.metrics.categorical_accuracy)
end)

test("sparse_categorical_accuracy uses integer labels", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 3 },
    "sparse_acc_predictions")
  local labels = tf.placeholder(graph, "int32", { 2 }, "sparse_acc_labels")
  local output = tfa.metrics.sparse_categorical_accuracy(graph, predictions,
    labels, { name = "sparse_acc" })
  local value = run(graph, {
    [predictions] = { { 0.8, 0.1, 0.1 }, { 0.2, 0.2, 0.6 } },
    [labels] = { 0, 2 },
  }, output)
  near(value, 1, 1e-6, "sparse categorical accuracy")
  assert_true(tfa.metrics.SparseCategoricalAccuracy ==
    tfa.metrics.sparse_categorical_accuracy)
end)

test("top_k_categorical_accuracy checks the top-k set", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 3 },
    "top_k_acc_predictions")
  local labels = tf.placeholder(graph, "float32", { 2, 3 },
    "top_k_acc_labels")
  local output = tfa.metrics.top_k_categorical_accuracy(graph, predictions,
    labels, { name = "top_k_acc", k = 2 })
  local value = run(graph, {
    [predictions] = { { 0.5, 0.3, 0.2 }, { 0.6, 0.2, 0.1 } },
    [labels] = { { 1, 0, 0 }, { 0, 0, 1 } },
  }, output)
  near(value, 0.5, 1e-6, "top-k categorical accuracy")
  assert_true(tfa.metrics.TopKCategoricalAccuracy ==
    tfa.metrics.top_k_categorical_accuracy)
end)

test("sparse_top_k_categorical_accuracy checks integer labels", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 3 },
    "sparse_top_k_acc_predictions")
  local labels = tf.placeholder(graph, "int32", { 2 },
    "sparse_top_k_acc_labels")
  local output = tfa.metrics.sparse_top_k_categorical_accuracy(graph,
    predictions, labels, { name = "sparse_top_k_acc", k = 2 })
  local value = run(graph, {
    [predictions] = { { 0.5, 0.3, 0.2 }, { 0.6, 0.2, 0.1 } },
    [labels] = { 0, 2 },
  }, output)
  near(value, 0.5, 1e-6, "sparse top-k categorical accuracy")
  assert_true(tfa.metrics.SparseTopKCategoricalAccuracy ==
    tfa.metrics.sparse_top_k_categorical_accuracy)
end)

test("hard_sigmoid clips the affine transform", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3 }, "hard_sigmoid_input")
  local output = tfa.activations.hard_sigmoid(graph, input, "hard_sigmoid")
  local values = run(graph, { [input] = { -4, 0, 4 } }, output)
  near(values[1], 0, 1e-6, "hard sigmoid low")
  near(values[2], 0.5, 1e-6, "hard sigmoid center")
  near(values[3], 1, 1e-6, "hard sigmoid high")
end)

test("softsign normalizes by one plus absolute value", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "softsign_input")
  local output = tfa.activations.softsign(graph, input, "softsign")
  local values = run(graph, { [input] = { 1, -1 } }, output)
  near(values[1], 0.5, 1e-6, "softsign positive")
  near(values[2], -0.5, 1e-6, "softsign negative")
end)

test("softplus is log(1 + exp(x))", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1 }, "softplus_input")
  local output = tfa.activations.softplus(graph, input, "softplus")
  local values = run(graph, { [input] = { 0 } }, output)
  near(values[1], math.log(2), 1e-6, "softplus zero")
end)

test("elu preserves positives and exponentiates negatives", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "elu_input")
  local output = tfa.activations.elu(graph, input, "elu")
  local values = run(graph, { [input] = { -1, 1 } }, output)
  near(values[1], math.exp(-1) - 1, 1e-6, "elu negative")
  near(values[2], 1, 1e-6, "elu positive")
end)

test("selu applies the standard scale and alpha", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "selu_input")
  local output = tfa.activations.selu(graph, input, "selu")
  local values = run(graph, { [input] = { -1, 1 } }, output)
  local scale = 1.0507009873554805
  local alpha = 1.6732632423543772
  near(values[1], scale * alpha * (math.exp(-1) - 1), 1e-6,
    "selu negative")
  near(values[2], scale, 1e-6, "selu positive")
end)

test("relu6 clips activations to six", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 3 }, "relu6_input")
  local output = tfa.activations.relu6(graph, input, "relu6")
  local values = run(graph, { [input] = { -1, 3, 8 } }, output)
  near(values[1], 0, 1e-6, "relu6 low")
  near(values[2], 3, 1e-6, "relu6 middle")
  near(values[3], 6, 1e-6, "relu6 high")
end)

test("leaky_relu applies alpha to negatives", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "leaky_input")
  local output = tfa.activations.leaky_relu(graph, input, 0.2, "leaky")
  local values = run(graph, { [input] = { -1, 2 } }, output)
  near(values[1], -0.2, 1e-6, "leaky negative")
  near(values[2], 2, 1e-6, "leaky positive")
end)

test("exponential applies exp", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "exp_input")
  local output = tfa.activations.exponential(graph, input, "exp")
  local values = run(graph, { [input] = { 0, 1 } }, output)
  near(values[1], 1, 1e-6, "exp zero")
  near(values[2], math.exp(1), 1e-6, "exp one")
end)

test("softmax normalizes the last axis", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "softmax_input")
  local output = tfa.activations.softmax(graph, input, "softmax")
  local values = run(graph, { [input] = { 1, 1 } }, output)
  near(values[1], 0.5, 1e-6, "softmax first")
  near(values[2], 0.5, 1e-6, "softmax second")
end)

test("log_softmax returns normalized log probabilities", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "log_softmax_input")
  local output = tfa.activations.log_softmax(graph, input, "log_softmax")
  local values = run(graph, { [input] = { 0, 0 } }, output)
  near(values[1], -math.log(2), 1e-6, "log softmax first")
  near(values[2], -math.log(2), 1e-6, "log softmax second")
end)

test("mean_squared_error averages squared differences", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mse_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mse_predictions")
  local output = tfa.losses.mean_squared_error(graph, labels, predictions,
    { name = "mse" })
  local value = run(graph, { [labels] = { 1, 2, 3 },
    [predictions] = { 1, 1, 5 } }, output)
  near(value, 5 / 3, 1e-6, "MSE")
  assert_true(tfa.losses.MeanSquaredError ==
    tfa.losses.mean_squared_error)
end)

test("mean_absolute_error averages absolute differences", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mae_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mae_predictions")
  local output = tfa.losses.mean_absolute_error(graph, labels, predictions,
    { name = "mae" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 1, 1e-6, "MAE")
  assert_true(tfa.losses.MeanAbsoluteError ==
    tfa.losses.mean_absolute_error)
end)

test("mean_absolute_percentage_error scales by one hundred", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mape_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mape_predictions")
  local output = tfa.losses.mean_absolute_percentage_error(graph, labels,
    predictions, { name = "mape" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 100 / 3, 1e-5, "MAPE")
  assert_true(tfa.losses.MeanAbsolutePercentageError ==
    tfa.losses.mean_absolute_percentage_error)
end)

test("mean_squared_logarithmic_error compares log1p values", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "msle_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "msle_predictions")
  local output = tfa.losses.mean_squared_logarithmic_error(graph, labels,
    predictions, { name = "msle" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 0.14178158, 1e-6, "MSLE")
  assert_true(tfa.losses.MeanSquaredLogarithmicError ==
    tfa.losses.mean_squared_logarithmic_error)
end)

test("binary_crossentropy supports probabilities and logits", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "bce_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "bce_predictions")
  local probability_loss = tfa.losses.binary_crossentropy(graph, labels,
    predictions, { name = "bce" })
  local logits_loss = tfa.losses.binary_crossentropy(graph, labels,
    predictions, { name = "bce_logits", from_logits = true })
  local session = tf.Session.new(graph)
  local values = session:run({
    [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 },
  }, { probability_loss, logits_loss })
  near(values[1]:totable(), -math.log(0.9), 1e-6, "BCE probabilities")
  session:close()
  local logits_graph = tf.Graph.new()
  local logits_labels = tf.placeholder(logits_graph, "float32", { 2 },
    "bce_logits_labels")
  local logits = tf.placeholder(logits_graph, "float32", { 2 },
    "bce_logits_input")
  local logits_output = tfa.losses.binary_crossentropy(logits_graph,
    logits_labels, logits, { name = "bce_logits", from_logits = true })
  local logits_session = tf.Session.new(logits_graph)
  local logits_value = logits_session:run({
    [logits_labels] = { 1, 0 },
    [logits] = { 2, -2 },
  }, { logits_output })[1]:totable()
  logits_session:close()
  near(logits_value, 0.126928, 1e-6, "BCE logits")
  assert_true(tfa.losses.BinaryCrossentropy ==
    tfa.losses.binary_crossentropy)
end)

test("categorical_crossentropy compares one-hot distributions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 },
    "cce_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "cce_predictions")
  local output = tfa.losses.categorical_crossentropy(graph, labels,
    predictions, { name = "cce" })
  local value = run(graph, {
    [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 0.9, 0.1 }, { 0.2, 0.8 } },
  }, output)
  near(value, 0.164252, 1e-6, "categorical crossentropy")
  assert_true(tfa.losses.CategoricalCrossentropy ==
    tfa.losses.categorical_crossentropy)
end)

test("sparse_categorical_crossentropy encodes integer labels", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 2 }, "scce_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "scce_predictions")
  local output = tfa.losses.sparse_categorical_crossentropy(graph, labels,
    predictions, { name = "scce", num_classes = 2 })
  local value = run(graph, {
    [labels] = { 0, 1 },
    [predictions] = { { 0.9, 0.1 }, { 0.2, 0.8 } },
  }, output)
  near(value, 0.164252, 1e-6, "sparse categorical crossentropy")
  assert_true(tfa.losses.SparseCategoricalCrossentropy ==
    tfa.losses.sparse_categorical_crossentropy)
end)

test("poisson loss uses positive rate predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "poisson_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "poisson_predictions")
  local output = tfa.losses.poisson(graph, labels, predictions,
    { name = "poisson" })
  local value = run(graph, { [labels] = { 1, 2 },
    [predictions] = { 2, 3 } }, output)
  near(value, 1.054814, 1e-6, "Poisson loss")
  assert_true(tfa.losses.Poisson == tfa.losses.poisson)
end)

test("cosine_similarity loss uses the last axis", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "cosine_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "cosine_predictions")
  local output = tfa.losses.cosine_similarity(graph, labels, predictions,
    { name = "cosine" })
  local identical = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 1, 0 } }, output)
  local orthogonal = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0, 1 } }, output)
  near(identical, -1, 1e-6, "cosine identical")
  near(orthogonal, 0, 1e-6, "cosine orthogonal")
  assert_true(tfa.losses.CosineSimilarity ==
    tfa.losses.cosine_similarity)
end)

test("categorical_hinge sums positive class margins", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 },
    "categorical_hinge_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "categorical_hinge_predictions")
  local output = tfa.losses.categorical_hinge(graph, labels, predictions,
    { name = "categorical_hinge" })
  local value = run(graph, {
    [labels] = { { 1, -1 }, { -1, 1 } },
    [predictions] = { { 0.8, 0.2 }, { 0.3, 0.7 } },
  }, output)
  near(value, 1.5, 1e-6, "categorical hinge")
  assert_true(tfa.losses.CategoricalHinge ==
    tfa.losses.categorical_hinge)
end)

test("EarlyStopping stops after metric patience", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "early_stop_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local callback = tfa.callbacks.EarlyStopping({ monitor = "loss",
    patience = 1 })
  callback.on_train_begin()
  for epoch, loss in ipairs({ 1.0, 0.9, 0.95, 0.96 }) do
    callback.on_epoch_end(epoch - 1, { loss = loss })
  end
  near(callback.best, 0.9, 1e-6, "EarlyStopping best")
  assert_eq(callback.wait, 2)
  assert_true(callback.stopped)
  assert_eq(callback.stopped_epoch, 3)
  session:close()
end)

test("History records epoch metric series", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "history_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local callback = tfa.callbacks.History()
  callback.on_train_begin({})
  callback.on_epoch_end(0, { loss = 1, accuracy = 0.5 })
  callback.on_epoch_end(1, { loss = 0.8, accuracy = 0.7 })
  assert_eq(#callback.epochs, 2)
  near(callback.history.loss[2], 0.8, 1e-6, "history loss")
  near(callback.history.accuracy[2], 0.7, 1e-6, "history accuracy")
  session:close()
end)

test("ModelCheckpoint saves improving epochs", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "checkpoint_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local saved = {}
  local model = { save_training = function(_, path) saved[#saved + 1] = path end }
  local callback = tfa.callbacks.ModelCheckpoint(
    "ckpt-{epoch}-{monitor}", { monitor = "loss", save_best_only = true })
  callback.on_train_begin()
  callback.on_epoch_end(0, { loss = 1 }, model)
  callback.on_epoch_end(1, { loss = 1.1 }, model)
  callback.on_epoch_end(2, { loss = 0.8 }, model)
  assert_eq(callback.save_count, 2)
  assert_eq(saved[1], "ckpt-0-1")
  assert_eq(saved[2], "ckpt-2-0.8")
  assert_eq(callback.saved_path, saved[2])
  session:close()
end)

test("LambdaCallback delegates lifecycle hooks", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "lambda_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local events = {}
  local callback = tfa.callbacks.LambdaCallback({
    on_train_begin = function() events[#events + 1] = "train_begin" end,
    on_epoch_end = function(epoch, logs)
      events[#events + 1] = "epoch_end:" .. epoch .. ":" .. logs.loss
    end,
  })
  callback.on_train_begin()
  callback.on_epoch_end(2, { loss = 0.5 })
  assert_eq(#events, 2)
  assert_eq(events[1], "train_begin")
  assert_eq(events[2], "epoch_end:2:0.5")
  session:close()
end)

test("ProgbarLogger tracks batches and formats metrics", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, 1, "progbar_value", "float32")
  local session = tf.Session.new(graph)
  session:run({}, {}, { value })
  local callback = tfa.callbacks.ProgbarLogger({ verbose = false })
  callback.on_train_begin({})
  callback.on_epoch_begin(0)
  callback.on_batch_end(0)
  callback.on_batch_end(1)
  callback.on_epoch_end(0, { loss = 0.5 })
  assert_eq(callback.batches, 2)
  assert_eq(callback.last_message, "loss: 0.5000")
  session:close()
end)

test("true_positives counts correct positive decisions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "tp_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "tp_predictions")
  local output = tfa.metrics.true_positives(graph, predictions, labels,
    { name = "tp" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "true positives")
  assert_true(tfa.metrics.TruePositives == tfa.metrics.true_positives)
end)

test("true_negatives counts correct negative decisions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "tn_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "tn_predictions")
  local output = tfa.metrics.true_negatives(graph, predictions, labels,
    { name = "tn" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "true negatives")
  assert_true(tfa.metrics.TrueNegatives == tfa.metrics.true_negatives)
end)

test("false_positives counts incorrect positive decisions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "fp_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "fp_predictions")
  local output = tfa.metrics.false_positives(graph, predictions, labels,
    { name = "fp" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "false positives")
  assert_true(tfa.metrics.FalsePositives == tfa.metrics.false_positives)
end)

test("false_negatives counts missed positive decisions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "fn_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "fn_predictions")
  local output = tfa.metrics.false_negatives(graph, predictions, labels,
    { name = "fn" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "false negatives")
  assert_true(tfa.metrics.FalseNegatives == tfa.metrics.false_negatives)
end)

test("specificity is the true-negative rate", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "specificity_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "specificity_predictions")
  local output = tfa.metrics.specificity(graph, predictions, labels,
    { name = "specificity" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 0.5, 1e-6, "specificity")
  assert_true(tfa.metrics.Specificity == tfa.metrics.specificity)
end)

test("true_positive_rate is sensitivity", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "tpr_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "tpr_predictions")
  local output = tfa.metrics.true_positive_rate(graph, predictions, labels,
    { name = "tpr" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 1, 1e-6, "true positive rate")
  assert_true(tfa.metrics.TruePositiveRate ==
    tfa.metrics.true_positive_rate)
end)

test("false_positive_rate uses negative support", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "fpr_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "fpr_predictions")
  local output = tfa.metrics.false_positive_rate(graph, predictions, labels,
    { name = "fpr" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 1 / 3, 1e-6, "false positive rate")
  assert_true(tfa.metrics.FalsePositiveRate ==
    tfa.metrics.false_positive_rate)
end)

test("false_negative_rate counts missed positives", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "fnr_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "fnr_predictions")
  local output = tfa.metrics.false_negative_rate(graph, predictions, labels,
    { name = "fnr" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 0, 1e-6, "false negative rate")
  assert_true(tfa.metrics.FalseNegativeRate ==
    tfa.metrics.false_negative_rate)
end)

test("negative_predictive_value uses predicted negatives", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "npv_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "npv_predictions")
  local output = tfa.metrics.negative_predictive_value(graph, predictions,
    labels, { name = "npv" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 1, 1e-6, "negative predictive value")
  assert_true(tfa.metrics.NegativePredictiveValue ==
    tfa.metrics.negative_predictive_value)
end)

test("balanced_accuracy averages sensitivity and specificity", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "balanced_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "balanced_predictions")
  local output = tfa.metrics.balanced_accuracy(graph, predictions, labels,
    { name = "balanced" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 5 / 6, 1e-6, "balanced accuracy")
  assert_true(tfa.metrics.BalancedAccuracy ==
    tfa.metrics.balanced_accuracy)
end)

test("mean_squared_error metric averages squared error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mse_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mse_metric_predictions")
  local output = tfa.metrics.mean_squared_error(graph, labels, predictions,
    { name = "mse_metric" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 5 / 3, 1e-6, "MSE metric")
  assert_true(tfa.metrics.MeanSquaredError ==
    tfa.metrics.mean_squared_error)
end)

test("mean_absolute_error metric averages absolute error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mae_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mae_metric_predictions")
  local output = tfa.metrics.mean_absolute_error(graph, labels, predictions,
    { name = "mae_metric" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 1, 1e-6, "MAE metric")
  assert_true(tfa.metrics.MeanAbsoluteError ==
    tfa.metrics.mean_absolute_error)
end)

test("mean_absolute_percentage_error metric scales by one hundred", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mape_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mape_metric_predictions")
  local output = tfa.metrics.mean_absolute_percentage_error(graph, labels,
    predictions, { name = "mape_metric" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 100 / 3, 1e-5, "MAPE metric")
  assert_true(tfa.metrics.MeanAbsolutePercentageError ==
    tfa.metrics.mean_absolute_percentage_error)
end)

test("root_mean_squared_error metric takes the square root", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "rmse_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "rmse_metric_predictions")
  local output = tfa.metrics.root_mean_squared_error(graph, labels,
    predictions, { name = "rmse_metric" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, math.sqrt(5 / 3), 1e-6, "RMSE metric")
  assert_true(tfa.metrics.RootMeanSquaredError ==
    tfa.metrics.root_mean_squared_error)
end)

test("mean_squared_logarithmic_error metric compares log1p values", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "msle_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "msle_metric_predictions")
  local output = tfa.metrics.mean_squared_logarithmic_error(graph, labels,
    predictions, { name = "msle_metric" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 0.14178158, 1e-6, "MSLE metric")
  assert_true(tfa.metrics.MeanSquaredLogarithmicError ==
    tfa.metrics.mean_squared_logarithmic_error)
end)

test("squared_hinge squares positive margins", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "squared_hinge_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "squared_hinge_predictions")
  local output = tfa.losses.squared_hinge(graph, labels, predictions,
    { name = "squared_hinge" })
  local value = run(graph, { [labels] = { 1, -1 },
    [predictions] = { 0.5, 1.5 } }, output)
  near(value, 3.25, 1e-6, "squared hinge")
  assert_true(tfa.losses.SquaredHinge == tfa.losses.squared_hinge)
end)

test("huber uses the smooth L1 formula", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "huber_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "huber_predictions")
  local output = tfa.losses.huber(graph, labels, predictions,
    { name = "huber" })
  local value = run(graph, { [labels] = { 0, 0 },
    [predictions] = { 1, 0 } }, output)
  near(value, (math.sqrt(2) - 1) / 2, 1e-6, "huber")
  assert_true(tfa.losses.Huber == tfa.losses.huber)
end)

test("log_loss dispatches binary crossentropy", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "log_loss_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "log_loss_predictions")
  local output = tfa.losses.log_loss(graph, labels, predictions,
    { name = "log_loss" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, -math.log(0.9), 1e-6, "log loss")
  assert_true(tfa.losses.LogLoss == tfa.losses.log_loss)
end)

test("categorical_focal_crossentropy modulates crossentropy", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 1, 2 },
    "categorical_focal_labels")
  local predictions = tf.placeholder(graph, "float32", { 1, 2 },
    "categorical_focal_predictions")
  local output = tfa.losses.categorical_focal_crossentropy(graph, labels,
    predictions, { name = "categorical_focal" })
  local value = run(graph, { [labels] = { { 1, 0 } },
    [predictions] = { { 0.9, 0.1 } } }, output)
  local expected = 0.25 * (1 - 0.9) * (1 - 0.9) * -math.log(0.9)
  near(value, expected, 1e-8, "categorical focal")
  assert_true(tfa.losses.CategoricalFocalCrossentropy ==
    tfa.losses.categorical_focal_crossentropy)
end)

test("sparse_categorical_focal_crossentropy encodes labels", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 1 },
    "sparse_focal_labels")
  local predictions = tf.placeholder(graph, "float32", { 1, 2 },
    "sparse_focal_predictions")
  local output = tfa.losses.sparse_categorical_focal_crossentropy(graph,
    labels, predictions, { name = "sparse_focal", num_classes = 2 })
  local value = run(graph, { [labels] = { 0 },
    [predictions] = { { 0.9, 0.1 } } }, output)
  local expected = 0.25 * (1 - 0.9) * (1 - 0.9) * -math.log(0.9)
  near(value, expected, 1e-8, "sparse categorical focal")
  assert_true(tfa.losses.SparseCategoricalFocalCrossentropy ==
    tfa.losses.sparse_categorical_focal_crossentropy)
end)

test("gaussian_noise is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2 }, "gaussian_noise_input", "float32")
  local output = tfa.layers.gaussian_noise(graph, input,
    { input_shape = { 2 }, training = false, name = "gaussian_noise" })
  local values = run(graph, {}, output)
  near(values[1], 1, 1e-6, "gaussian noise first")
  near(values[2], 2, 1e-6, "gaussian noise second")
  assert_true(tfa.layers.GaussianNoise == tfa.layers.gaussian_noise)
end)

test("gaussian_dropout is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 3, 4 }, "gaussian_dropout_input",
    "float32")
  local output = tfa.layers.gaussian_dropout(graph, input,
    { input_shape = { 2 }, training = false, name = "gaussian_dropout" })
  local values = run(graph, {}, output)
  near(values[1], 3, 1e-6, "gaussian dropout first")
  near(values[2], 4, 1e-6, "gaussian dropout second")
  assert_true(tfa.layers.GaussianDropout == tfa.layers.gaussian_dropout)
end)

test("dropout masks and rescales activations", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "dropout_input")
  local output = tfa.layers.dropout(graph, input,
    { input_shape = { 2 }, rate = 0.5, seed = 3, name = "dropout" })
  local values = run(graph, { [input] = { 1, -2 } }, output)
  for index = 1, 2 do
    assert_true(math.abs(values[index]) < 1e-6 or
      math.abs(values[index]) > 1.9, "dropout output scale")
  end
  assert_true(tfa.layers.Dropout == tfa.layers.dropout)
end)

test("activity_regularization reports L1 and L2 penalties", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, -2 }, "activity_input", "float32")
  local layer = tfa.layers.activity_regularization(graph, input,
    { l1 = 0.1, l2 = 0.2, name = "activity" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { layer.output, layer.regularization_loss })
  near(values[1]:totable()[1], 1, 1e-6, "activity output")
  near(values[2]:totable(), 1.3, 1e-6, "activity regularization")
  assert_true(tfa.layers.ActivityRegularization ==
    tfa.layers.activity_regularization)
  session:close()
end)

test("rescaling applies scale and offset", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "rescale_input")
  local output = tfa.layers.rescaling(graph, input,
    { scale = 2, offset = -1, name = "rescale" })
  local values = run(graph, { [input] = { 1, -2 } }, output)
  near(values[1], 1, 1e-6, "rescale first")
  near(values[2], -5, 1e-6, "rescale second")
  assert_true(tfa.layers.Rescaling == tfa.layers.rescaling)
end)

local function run_optimizer_step(name)
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, { { 1 } }, name .. "_weight",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, name .. "_gradient",
    "float32")
  local loss = tf.reduce_sum(graph, tf.mul(graph, weight.read, gradient,
    name .. "_weighted", "float32"), { 0, 1 }, name .. "_loss", "float32")
  local targets, gradients, state = tfa.optimizers[name](graph, loss,
    { weight }, { learning_rate = 0.01, name = name .. "_optimizer" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  local initializers = { weight.initializer }
  for _, initializer in ipairs(state.initializers or {}) do
    initializers[#initializers + 1] = initializer
  end
  session:run({}, {}, initializers)
  session:run({}, {}, targets)
  local value = session:run({}, { weight.read })[1]:totable()[1][1]
  session:close()
  return value
end

test("Adam wrapper updates variables", function()
  near(run_optimizer_step("Adam"), 0.99, 1e-6, "Adam step")
end)

test("Nadam wrapper updates variables", function()
  near(run_optimizer_step("Nadam"), 0.9810001, 1e-6, "Nadam step")
end)

test("Adagrad wrapper updates variables", function()
  near(run_optimizer_step("Adagrad"), 0.99, 1e-6, "Adagrad step")
end)

test("Adadelta wrapper updates variables", function()
  near(run_optimizer_step("Adadelta"), 0.99999553, 1e-6, "Adadelta step")
end)

test("Momentum wrapper updates variables", function()
  near(run_optimizer_step("Momentum"), 0.999, 1e-6, "Momentum step")
end)

test("random_flip_left_right is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "random_flip_lr_input", "float32")
  local output = tfa.image.random_flip_left_right(graph, input,
    { training = false, name = "random_flip_lr" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random flip lr first")
  near(values[1][2][2][1], 4, 1e-6, "random flip lr last")
  assert_true(tfa.image.RandomFlipLeftRight ==
    tfa.image.random_flip_left_right)
end)

test("random_flip_up_down is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "random_flip_ud_input", "float32")
  local output = tfa.image.random_flip_up_down(graph, input,
    { training = false, name = "random_flip_ud" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random flip ud first")
  near(values[1][2][2][1], 4, 1e-6, "random flip ud last")
  assert_true(tfa.image.RandomFlipUpDown == tfa.image.random_flip_up_down)
end)

test("random_rotate supports a fixed zero-angle range", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "random_rotate_input", "float32")
  local output = tfa.image.random_rotate(graph, input,
    { input_shape = { 1, 2, 2, 1 }, min_angle = 0, max_angle = 0,
      name = "random_rotate" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random rotate first")
  near(values[1][2][2][1], 4, 1e-6, "random rotate last")
  assert_true(tfa.image.RandomRotate == tfa.image.random_rotate)
end)

test("random_translate supports a fixed zero offset", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "random_translate_input", "float32")
  local output = tfa.image.random_translate(graph, input,
    { input_shape = { 1, 2, 2, 1 }, max_dx = 0, max_dy = 0,
      name = "random_translate" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random translate first")
  near(values[1][2][2][1], 4, 1e-6, "random translate last")
  assert_true(tfa.image.RandomTranslate == tfa.image.random_translate)
end)

test("random_shear supports a fixed zero level", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "random_shear_input", "float32")
  local output = tfa.image.random_shear(graph, input,
    { input_shape = { 1, 2, 2, 1 }, max_shear = 0, name = "random_shear" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random shear first")
  near(values[1][2][2][1], 4, 1e-6, "random shear last")
  assert_true(tfa.image.RandomShear == tfa.image.random_shear)
end)

test("random_gamma supports a fixed gamma range", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.2 }, { 0.6 } },
    { { 0.9 }, { 0.4 } } } }, "random_gamma_input", "float32")
  local output = tfa.image.random_gamma(graph, input,
    { min_gamma = 1, max_gamma = 1, name = "random_gamma" })
  local values = run(graph, {}, output)
  near(values[1][1][2][1], 0.6, 1e-6, "random gamma")
  assert_true(tfa.image.RandomGamma == tfa.image.random_gamma)
end)

test("random_invert can always invert", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.2 }, { 0.6 } },
    { { 0.9 }, { 0.4 } } } }, "random_invert_input", "float32")
  local output = tfa.image.random_invert(graph, input,
    { probability = 1, name = "random_invert" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0.8, 1e-6, "random invert first")
  near(values[1][2][1][1], 0.1, 1e-6, "random invert second")
  assert_true(tfa.image.RandomInvert == tfa.image.random_invert)
end)

test("random_solarize inverts values above the threshold", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.2 }, { 0.6 } },
    { { 0.9 }, { 0.4 } } } }, "random_solarize_input", "float32")
  local output = tfa.image.random_solarize(graph, input,
    { threshold = 0.5, name = "random_solarize" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0.2, 1e-6, "solarize low")
  near(values[1][2][2][1], 0.4, 1e-6, "solarize high")
  assert_true(tfa.image.RandomSolarize == tfa.image.random_solarize)
end)

test("random_posterize quantizes channels", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.2 }, { 0.6 } },
    { { 0.9 }, { 0.4 } } } }, "random_posterize_input", "float32")
  local output = tfa.image.random_posterize(graph, input,
    { bits = 2, name = "random_posterize" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "posterize low")
  near(values[1][1][2][1], 0.5, 1e-6, "posterize mid")
  near(values[1][2][1][1], 0.75, 1e-6, "posterize high")
  assert_true(tfa.image.RandomPosterize == tfa.image.random_posterize)
end)

test("random_equalize can always equalize", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 0 }, { 0 }, { 1 } },
    { { 2 }, { 2 }, { 2 } } }, "random_equalize_input", "uint8")
  local output = tfa.image.random_equalize(graph, input,
    { probability = 1, input_shape = { 2, 3, 1 }, bins = 4,
      name = "random_equalize" })
  local values = run(graph, {}, output)
  near(values[1][1][1], 0, 0, "random equalize low")
  near(values[1][3][1], 2, 0, "random equalize mid")
  near(values[2][1][1], 3, 0, "random equalize high")
  assert_true(tfa.image.RandomEqualize == tfa.image.random_equalize)
end)

test("positive_predictive_value is precision", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "ppv_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "ppv_predictions")
  local output = tfa.metrics.positive_predictive_value(graph, predictions,
    labels, { name = "ppv" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 2 / 3, 1e-6, "positive predictive value")
  assert_true(tfa.metrics.PositivePredictiveValue ==
    tfa.metrics.positive_predictive_value)
end)

test("false_discovery_rate uses predicted positives", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "fdr_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "fdr_predictions")
  local output = tfa.metrics.false_discovery_rate(graph, predictions, labels,
    { name = "fdr" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 1 / 3, 1e-6, "false discovery rate")
  assert_true(tfa.metrics.FalseDiscoveryRate ==
    tfa.metrics.false_discovery_rate)
end)

test("false_omission_rate uses predicted negatives", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "for_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "for_predictions")
  local output = tfa.metrics.false_omission_rate(graph, predictions, labels,
    { name = "for" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 0, 1e-6, "false omission rate")
  assert_true(tfa.metrics.FalseOmissionRate ==
    tfa.metrics.false_omission_rate)
end)

test("prevalence reports the positive label fraction", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "prevalence_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "prevalence_predictions")
  local output = tfa.metrics.prevalence(graph, predictions, labels,
    { name = "prevalence" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 0.4, 1e-6, "prevalence")
  assert_true(tfa.metrics.Prevalence == tfa.metrics.prevalence)
end)

test("accuracy reports correct decisions", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 5 }, "accuracy_labels")
  local predictions = tf.placeholder(graph, "float32", { 5 },
    "accuracy_predictions")
  local output = tfa.metrics.accuracy(graph, predictions, labels,
    { name = "accuracy" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0, 0 },
    [predictions] = { 0.9, 0.8, 0.7, 0.1, 0.2 } }, output)
  near(value, 0.8, 1e-6, "accuracy")
  assert_true(tfa.metrics.Accuracy == tfa.metrics.accuracy)
end)

test("dice_coefficient uses twice the overlap", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "dice_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "dice_predictions")
  local output = tfa.metrics.dice_coefficient(graph, predictions, labels,
    { name = "dice" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 0.5, 1e-6, "dice coefficient")
  assert_true(tfa.metrics.DiceCoefficient == tfa.metrics.dice_coefficient)
end)

test("jaccard_index uses the binary union", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "jaccard_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "jaccard_predictions")
  local output = tfa.metrics.jaccard_index(graph, predictions, labels,
    { name = "jaccard" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1 / 3, 1e-6, "jaccard index")
  assert_true(tfa.metrics.JaccardIndex == tfa.metrics.jaccard_index)
end)

test("positive_likelihood_ratio divides sensitivity by FPR", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "lrpos_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "lrpos_predictions")
  local output = tfa.metrics.positive_likelihood_ratio(graph, predictions,
    labels, { name = "lrpos" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "positive likelihood ratio")
  assert_true(tfa.metrics.PositiveLikelihoodRatio ==
    tfa.metrics.positive_likelihood_ratio)
end)

test("negative_likelihood_ratio divides FNR by specificity", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "lrneg_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "lrneg_predictions")
  local output = tfa.metrics.negative_likelihood_ratio(graph, predictions,
    labels, { name = "lrneg" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "negative likelihood ratio")
  assert_true(tfa.metrics.NegativeLikelihoodRatio ==
    tfa.metrics.negative_likelihood_ratio)
end)

test("diagnostic_odds_ratio divides likelihood ratios", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 4 }, "dor_labels")
  local predictions = tf.placeholder(graph, "float32", { 4 },
    "dor_predictions")
  local output = tfa.metrics.diagnostic_odds_ratio(graph, predictions, labels,
    { name = "dor" })
  local value = run(graph, { [labels] = { 1, 1, 0, 0 },
    [predictions] = { 0.9, 0.2, 0.8, 0.1 } }, output)
  near(value, 1, 1e-6, "diagnostic odds ratio")
  assert_true(tfa.metrics.DiagnosticOddsRatio ==
    tfa.metrics.diagnostic_odds_ratio)
end)

test("CenteredRMSprop wrapper updates variables", function()
  near(run_optimizer_step("CenteredRMSprop"), 0.9666667, 1e-6,
    "CenteredRMSprop step")
end)

test("ProximalAdagrad wrapper updates variables", function()
  near(run_optimizer_step("ProximalAdagrad"), 0.99, 1e-6,
    "ProximalAdagrad step")
end)

test("Ftrl wrapper updates variables", function()
  near(run_optimizer_step("Ftrl"), 0.98999995, 1e-6, "Ftrl step")
end)

test("AMSGrad wrapper updates variables", function()
  near(run_optimizer_step("AMSGrad"), 0.96837735, 1e-6, "AMSGrad step")
end)

test("Lion wrapper updates variables", function()
  near(run_optimizer_step("Lion"), 0.99, 1e-6, "Lion step")
end)

test("l1 regularizer sums absolute weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "l1_input")
  local output = tfa.regularizers.l1(graph, input,
    { factor = 0.1, name = "l1" })
  local value = run(graph, { [input] = { 1, -2 } }, output)
  near(value, 0.3, 1e-6, "l1 regularizer")
end)

test("l2 regularizer sums squared weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "l2_input")
  local output = tfa.regularizers.l2(graph, input,
    { factor = 0.1, name = "l2" })
  local value = run(graph, { [input] = { 3, 4 } }, output)
  near(value, 2.5, 1e-6, "l2 regularizer")
end)

test("l1_l2 combines both penalties", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "l1_l2_input")
  local output = tfa.regularizers.l1_l2(graph, input,
    { l1 = 0.1, l2 = 0.1, name = "l1_l2" })
  local value = run(graph, { [input] = { 1, -2 } }, output)
  near(value, 0.8, 1e-6, "l1_l2 regularizer")
end)

test("orthogonal regularizer penalizes gram deviation", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "orthogonal_input",
    "float32")
  local output = tfa.regularizers.orthogonal(graph, input,
    { factor = 1, input_shape = { 2, 2 }, name = "orthogonal" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "orthogonal regularizer")
end)

test("total_variation sums neighboring differences", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2 }, { 4, 8 } },
    "total_variation_input", "float32")
  local output = tfa.regularizers.total_variation(graph, input,
    { factor = 1, input_shape = { 2, 2 }, name = "total_variation" })
  local value = run(graph, {}, output)
  near(value, 14, 1e-6, "total variation")
end)

test("binary_crossentropy metric measures log loss", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "bce_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "bce_metric_predictions")
  local output = tfa.metrics.binary_crossentropy(graph, labels, predictions,
    { name = "bce_metric" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, -math.log(0.9), 1e-6, "binary crossentropy metric")
  assert_true(tfa.metrics.BinaryCrossentropy ==
    tfa.metrics.binary_crossentropy)
end)

test("categorical_crossentropy metric measures log loss", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 },
    "cce_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "cce_metric_predictions")
  local output = tfa.metrics.categorical_crossentropy(graph, labels,
    predictions, { name = "cce_metric" })
  local value = run(graph, {
    [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 0.9, 0.1 }, { 0.2, 0.8 } },
  }, output)
  near(value, 0.164252, 1e-6, "categorical crossentropy metric")
  assert_true(tfa.metrics.CategoricalCrossentropy ==
    tfa.metrics.categorical_crossentropy)
end)

test("sparse_categorical_crossentropy metric accepts integer labels", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "int32", { 2 },
    "scce_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "scce_metric_predictions")
  local output = tfa.metrics.sparse_categorical_crossentropy(graph, labels,
    predictions, { name = "scce_metric", num_classes = 2 })
  local value = run(graph, {
    [labels] = { 0, 1 },
    [predictions] = { { 0.9, 0.1 }, { 0.2, 0.8 } },
  }, output)
  near(value, 0.164252, 1e-6, "sparse crossentropy metric")
  assert_true(tfa.metrics.SparseCategoricalCrossentropy ==
    tfa.metrics.sparse_categorical_crossentropy)
end)

test("kullback_leibler_divergence metric measures distribution shift", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "kl_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "kl_metric_predictions")
  local output = tfa.metrics.kullback_leibler_divergence(graph, labels,
    predictions, { name = "kl_metric" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, -math.log(0.9), 1e-6, "KL metric")
  assert_true(tfa.metrics.KullbackLeiblerDivergence ==
    tfa.metrics.kullback_leibler_divergence)
end)

test("poisson metric measures count error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "poisson_metric_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "poisson_metric_predictions")
  local output = tfa.metrics.poisson(graph, labels, predictions,
    { name = "poisson_metric" })
  local value = run(graph, { [labels] = { 1, 2 },
    [predictions] = { 2, 3 } }, output)
  near(value, 1.054814, 1e-6, "Poisson metric")
  assert_true(tfa.metrics.Poisson == tfa.metrics.poisson)
end)

test("max_norm constrains row norms", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "max_norm_input")
  local output = tfa.constraints.max_norm(graph, input, 2,
    { axis = 0, name = "max_norm" })
  local values = run(graph, { [input] = { { 3, 0 }, { 0, 4 } } }, output)
  near(values[1][1], 2, 1e-6, "max norm first")
  near(values[2][2], 2, 1e-6, "max norm second")
end)

test("unit_norm normalizes rows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "unit_norm_input")
  local output = tfa.constraints.unit_norm(graph, input,
    { axis = 1, name = "unit_norm" })
  local values = run(graph, { [input] = { { 3, 4 }, { 0, 2 } } }, output)
  near(values[1][1], 0.6, 1e-6, "unit norm first")
  near(values[1][2], 0.8, 1e-6, "unit norm second")
  near(values[2][2], 1, 1e-6, "unit norm third")
end)

test("non_neg clips negative weights", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "non_neg_input")
  local output = tfa.constraints.non_neg(graph, input, { name = "non_neg" })
  local values = run(graph, { [input] = { -1, 2 } }, output)
  near(values[1], 0, 1e-6, "non negative low")
  near(values[2], 2, 1e-6, "non negative high")
end)

test("min_max_norm clamps row norms", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 },
    "min_max_norm_input")
  local output = tfa.constraints.min_max_norm(graph, input, 1, 2,
    { axis = 1, name = "min_max_norm" })
  local values = run(graph, { [input] = { { 1, 0 }, { 5, 0 } } }, output)
  near(values[1][1], 1, 1e-6, "min max low")
  near(values[2][1], 2, 1e-6, "min max high")
end)

test("radial normalizes rank-2 rows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 2 }, "radial_input")
  local output = tfa.constraints.radial(graph, input,
    { input_shape = { 2, 2 }, name = "radial" })
  local values = run(graph, { [input] = { { 3, 4 }, { 0, 2 } } }, output)
  near(values[1][1], 0.6, 1e-6, "radial first")
  near(values[2][2], 1, 1e-6, "radial second")
end)

test("max_pool2d extracts window maxima", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "max_pool_input")
  local output = tfa.layers.max_pool2d(graph, input, 2, { name = "max_pool" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 4, 1e-6, "max pool")
  assert_true(tfa.layers.MaxPool2D == tfa.layers.max_pool2d)
end)

test("avg_pool2d averages windows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "avg_pool_input")
  local output = tfa.layers.avg_pool2d(graph, input, 2, { name = "avg_pool" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 2.5, 1e-6, "avg pool")
  assert_true(tfa.layers.AvgPool2D == tfa.layers.avg_pool2d)
end)

test("global_avg_pool2d averages spatial dimensions", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "global_avg_input")
  local output = tfa.layers.global_avg_pool2d(graph, input,
    { name = "global_avg" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1], 2.5, 1e-6, "global avg pool")
  assert_true(tfa.layers.GlobalAvgPool2D == tfa.layers.global_avg_pool2d)
end)

test("global_max_pool2d maximizes spatial dimensions", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "global_max_input")
  local output = tfa.layers.global_max_pool2d(graph, input,
    { name = "global_max" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1], 4, 1e-6, "global max pool")
  assert_true(tfa.layers.GlobalMaxPool2D == tfa.layers.global_max_pool2d)
end)

test("flatten preserves batch and flattens features", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "flatten_input")
  local output = tfa.layers.flatten(graph, input,
    { input_shape = { 1, 2, 2, 1 }, name = "flatten" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  assert_eq(#values[1], 4)
  near(values[1][4], 4, 1e-6, "flatten last")
  assert_true(tfa.layers.Flatten == tfa.layers.flatten)
end)

test("zeros initializer creates a zero tensor", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.zeros({ 2, 3 }),
    "zeros_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]
  assert_eq(table.concat(values:shape(), ","), "2,3")
  near(values:totable()[1][1], 0, 0, "zeros value")
  session:close()
end)

test("ones initializer creates a unit tensor", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.ones({ 2 }),
    "ones_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  near(values[1], 1, 0, "ones first")
  near(values[2], 1, 0, "ones second")
  session:close()
end)

test("constant initializer fills a value", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.constant({ 2 }, 7),
    "constant_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  near(values[1], 7, 1e-6, "constant first")
  near(values[2], 7, 1e-6, "constant second")
  session:close()
end)

test("random_normal initializer creates finite values", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.random_normal({ 3, 2 },
    { mean = 1, stddev = 0.1, seed = 1 }), "random_normal_weight",
    { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 2 do
      assert_true(values[row][column] == values[row][column],
        "random normal should be finite")
    end
  end
  session:close()
end)

test("truncated_normal initializer respects the limit", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.truncated_normal({ 4, 4 },
    { mean = 0, stddev = 0.1, limit = 2, seed = 2 }),
    "truncated_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 4 do
    for column = 1, 4 do
      assert_true(math.abs(values[row][column]) <= 0.2 + 1e-6,
        "truncated normal should respect the limit")
    end
  end
  session:close()
end)

test("glorot_uniform initializer respects fan bounds", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.glorot_uniform({ 3, 4 },
    { seed = 1 }), "glorot_uniform_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  local limit = math.sqrt(6 / 7) + 1e-6
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(math.abs(values[row][column]) <= limit,
        "glorot uniform bound")
    end
  end
  session:close()
end)

test("glorot_normal initializer creates finite values", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.glorot_normal({ 3, 4 },
    { seed = 2 }), "glorot_normal_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(values[row][column] == values[row][column],
        "glorot normal finite")
    end
  end
  session:close()
end)

test("he_uniform initializer respects fan-in bounds", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.he_uniform({ 3, 4 },
    { seed = 3 }), "he_uniform_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  local limit = math.sqrt(2) + 1e-6
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(math.abs(values[row][column]) <= limit,
        "he uniform bound")
    end
  end
  session:close()
end)

test("he_normal initializer creates finite values", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.he_normal({ 3, 4 },
    { seed = 4 }), "he_normal_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(values[row][column] == values[row][column],
        "he normal finite")
    end
  end
  session:close()
end)

test("lecun_uniform initializer respects fan-in bounds", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.lecun_uniform({ 3, 4 },
    { seed = 5 }), "lecun_uniform_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(math.abs(values[row][column]) <= 1 + 1e-6,
        "lecun uniform bound")
    end
  end
  session:close()
end)

test("orthogonal initializer creates orthonormal columns", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.orthogonal({ 3, 3 },
    { seed = 1 }), "orthogonal_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  local norm = 0
  for row = 1, 3 do norm = norm + values[row][1] * values[row][1] end
  near(norm, 1, 1e-5, "orthogonal column norm")
  local dot = 0
  for row = 1, 3 do dot = dot + values[row][1] * values[row][2] end
  near(dot, 0, 1e-5, "orthogonal column dot")
  session:close()
end)

test("identity initializer creates an identity matrix", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.identity({ 3, 3 }),
    "identity_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  near(values[1][1], 1, 0, "identity diagonal")
  near(values[1][2], 0, 0, "identity off-diagonal")
  near(values[3][3], 1, 0, "identity last")
  session:close()
end)

test("random_uniform initializer respects bounds", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.random_uniform({ 3, 4 },
    { minval = 0.1, maxval = 0.2, seed = 2 }), "random_uniform_weight",
    { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(values[row][column] >= 0.1 - 1e-6 and
        values[row][column] <= 0.2 + 1e-6, "random uniform bounds")
    end
  end
  session:close()
end)

test("variance_scaling initializer uses the requested fan", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph,
    tfa.initializers.variance_scaling({ 3, 4 },
      { scale = 2, mode = "fan_in", distribution = "uniform", seed = 3 }),
    "variance_scaling_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  local limit = math.sqrt(2) + 1e-6
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(math.abs(values[row][column]) <= limit,
        "variance scaling bound")
    end
  end
  session:close()
end)

test("lecun_normal initializer creates finite values", function()
  local graph = tf.Graph.new()
  local weight = tf.variable(graph, tfa.initializers.lecun_normal({ 3, 4 },
    { seed = 4 }), "lecun_normal_weight", { dtype = "float32" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { weight.initializer })
  local values = session:run({}, { weight.read })[1]:totable()
  for row = 1, 3 do
    for column = 1, 4 do
      assert_true(values[row][column] == values[row][column],
        "lecun normal finite")
    end
  end
  session:close()
end)

test("permute transposes non-batch axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 3 }, "permute_input")
  local output = tfa.layers.permute(graph, input, { 2, 1 },
    { input_shape = { 1, 2, 3 }, name = "permute" })
  local values = run(graph, { [input] = { { { 1, 2, 3 }, { 4, 5, 6 } } } },
    output)
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "1,3,2")
  near(values[1][3][2], 6, 1e-6, "permute value")
  assert_true(tfa.layers.Permute == tfa.layers.permute)
end)

test("repeat_vector repeats rank-2 features", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 },
    "repeat_input")
  local output = tfa.layers.repeat_vector(graph, input, 3,
    { input_shape = { 1, 2 }, name = "repeat" })
  local values = run(graph, { [input] = { { 1, 2 } } }, output)
  assert_eq(#values[1], 3)
  near(values[1][2][1], 1, 1e-6, "repeat value")
  assert_true(tfa.layers.RepeatVector == tfa.layers.repeat_vector)
end)

test("reshape layer changes non-batch dimensions", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 3 },
    "reshape_layer_input")
  local output = tfa.layers.reshape(graph, input, { 3, 2 },
    { input_shape = { 1, 2, 3 }, name = "reshape_layer" })
  local values = run(graph, { [input] = { { { 1, 2, 3 }, { 4, 5, 6 } } } },
    output)
  assert_eq(table.concat({ #values, #values[1], #values[1][1] }, ","),
    "1,3,2")
  near(values[1][3][2], 6, 1e-6, "reshape value")
  assert_true(tfa.layers.Reshape == tfa.layers.reshape)
end)

test("up_sampling2d repeats spatial values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "upsample_input")
  local output = tfa.layers.up_sampling2d(graph, input, 2,
    { input_shape = { 1, 2, 2, 1 }, name = "upsample" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  assert_eq(#values[1], 4)
  assert_eq(#values[1][1], 4)
  near(values[1][1][1][1], 1, 1e-6, "upsample corner")
  assert_true(tfa.layers.UpSampling2D == tfa.layers.up_sampling2d)
end)

test("zero_padding2d pads spatial borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "padding_input")
  local output = tfa.layers.zero_padding2d(graph, input, 1,
    { input_shape = { 1, 2, 2, 1 }, name = "padding" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  assert_eq(#values[1], 4)
  assert_eq(#values[1][1], 4)
  near(values[1][1][1][1], 0, 1e-6, "padding border")
  near(values[1][2][2][1], 1, 1e-6, "padding center")
  assert_true(tfa.layers.ZeroPadding2D == tfa.layers.zero_padding2d)
end)

local function constant_image_5x5()
  local batch = {}
  for row = 1, 5 do
    batch[row] = {}
    for column = 1, 5 do batch[row][column] = { 1 } end
  end
  return { batch }
end

test("box_blur averages constant images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "box_blur_input")
  local output = tfa.image.box_blur(graph, input,
    { input_shape = { 1, 5, 5, 1 }, name = "box_blur" })
  local values = run(graph, { [input] = constant_image_5x5() }, output)
  assert_eq(#values[1], 3)
  near(values[1][2][2][1], 1, 1e-6, "box blur value")
  assert_true(tfa.image.BoxBlur == tfa.image.box_blur)
end)

test("sharpen preserves constant images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "sharpen_input")
  local output = tfa.image.sharpen(graph, input,
    { input_shape = { 1, 5, 5, 1 }, name = "sharpen" })
  local values = run(graph, { [input] = constant_image_5x5() }, output)
  near(values[1][2][2][1], 1, 1e-6, "sharpen value")
  assert_true(tfa.image.Sharpen == tfa.image.sharpen)
end)

test("emboss preserves constant images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "emboss_input")
  local output = tfa.image.emboss(graph, input,
    { input_shape = { 1, 5, 5, 1 }, name = "emboss" })
  local values = run(graph, { [input] = constant_image_5x5() }, output)
  near(values[1][2][2][1], 1, 1e-6, "emboss value")
  assert_true(tfa.image.Emboss == tfa.image.emboss)
end)

test("edge_detect cancels constant images", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "edge_detect_input")
  local output = tfa.image.edge_detect(graph, input,
    { input_shape = { 1, 5, 5, 1 }, name = "edge_detect" })
  local values = run(graph, { [input] = constant_image_5x5() }, output)
  near(values[1][2][2][1], 0, 1e-6, "edge detect value")
  assert_true(tfa.image.EdgeDetect == tfa.image.edge_detect)
end)

test("motion_blur averages a horizontal window", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 5, 1 },
    "motion_blur_input")
  local output = tfa.image.motion_blur(graph, input,
    { input_shape = { 1, 5, 5, 1 }, name = "motion_blur" })
  local values = run(graph, { [input] = constant_image_5x5() }, output)
  assert_eq(#values[1], 5)
  assert_eq(#values[1][1], 1)
  near(values[1][3][1][1], 1, 1e-6, "motion blur value")
  assert_true(tfa.image.MotionBlur == tfa.image.motion_blur)
end)

local function hollow_image_3x3()
  return { {
    { { 1 }, { 1 }, { 1 } },
    { { 1 }, { 0 }, { 1 } },
    { { 1 }, { 1 }, { 1 } },
  } }
end

test("dilate2d takes local maxima", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "dilate_input")
  local output = tfa.image.dilate2d(graph, input, 3, { name = "dilate" })
  local values = run(graph, { [input] = hollow_image_3x3() }, output)
  near(values[1][2][2][1], 1, 1e-6, "dilate center")
  assert_true(tfa.image.Dilate2D == tfa.image.dilate2d)
end)

test("erode2d takes local minima", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "erode_input")
  local output = tfa.image.erode2d(graph, input, 3, { name = "erode" })
  local values = run(graph, { [input] = hollow_image_3x3() }, output)
  near(values[1][1][1][1], 0, 1e-6, "erode corner")
  near(values[1][2][2][1], 0, 1e-6, "erode center")
  assert_true(tfa.image.Erode2D == tfa.image.erode2d)
end)

test("morphological_gradient subtracts erosion from dilation", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "gradient_input")
  local output = tfa.image.morphological_gradient(graph, input, 3,
    { name = "gradient" })
  local values = run(graph, { [input] = hollow_image_3x3() }, output)
  near(values[1][1][1][1], 1, 1e-6, "gradient corner")
  near(values[1][2][2][1], 1, 1e-6, "gradient center")
  assert_true(tfa.image.MorphologicalGradient ==
    tfa.image.morphological_gradient)
end)

test("threshold binarizes values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "threshold_input")
  local output = tfa.image.threshold(graph, input,
    { threshold = 0.5, name = "threshold" })
  local values = run(graph, { [input] = hollow_image_3x3() }, output)
  near(values[1][1][1][1], 1, 1e-6, "threshold one")
  near(values[1][2][2][1], 0, 1e-6, "threshold zero")
  assert_true(tfa.image.Threshold == tfa.image.threshold)
end)

test("invert subtracts values from one", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "invert_input")
  local output = tfa.image.invert(graph, input, { name = "invert" })
  local values = run(graph, { [input] = hollow_image_3x3() }, output)
  near(values[1][1][1][1], 0, 1e-6, "invert one")
  near(values[1][2][2][1], 1, 1e-6, "invert zero")
  assert_true(tfa.image.Invert == tfa.image.invert)
end)

test("group_lasso sums group norms", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "group_lasso_input")
  local output = tfa.regularizers.group_lasso(graph, input,
    { groups = 2, input_shape = { 4 }, factor = 1, name = "group_lasso" })
  local value = run(graph, { [input] = { 1, 3, 6, 0 } }, output)
  near(value, math.sqrt(10) + 6, 1e-6, "group lasso")
end)

test("elastic_net blends L1 and L2", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "elastic_input")
  local output = tfa.regularizers.elastic_net(graph, input,
    { factor = 0.1, l1_ratio = 0.5, name = "elastic_net" })
  local value = run(graph, { [input] = { 1, 3, 6, 0 } }, output)
  near(value, 2.8, 1e-6, "elastic net")
end)

test("unit_norm_penalty penalizes norm deviation", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "unit_penalty_input")
  local output = tfa.regularizers.unit_norm_penalty(graph, input,
    { factor = 1, name = "unit_penalty" })
  local value = run(graph, { [input] = { 1, 3, 6, 0 } }, output)
  near(value, (math.sqrt(46) - 1) ^ 2, 1e-6, "unit norm penalty")
end)

test("max_norm_penalty penalizes excess norm", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "max_penalty_input")
  local output = tfa.regularizers.max_norm_penalty(graph, input,
    { factor = 1, max_value = 2, name = "max_penalty" })
  local value = run(graph, { [input] = { 1, 3, 6, 0 } }, output)
  near(value, (math.sqrt(46) - 2) ^ 2, 1e-6, "max norm penalty")
end)

test("smoothness penalizes neighboring differences", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "smoothness_input")
  local output = tfa.regularizers.smoothness(graph, input,
    { factor = 1, input_shape = { 4 }, name = "smoothness" })
  local value = run(graph, { [input] = { 1, 3, 6, 0 } }, output)
  near(value, 49, 1e-6, "smoothness")
end)

test("transpose_image swaps spatial axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "transpose_image_input")
  local output = tfa.image.transpose_image(graph, input,
    { name = "transpose_image" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 1, 1e-6, "transpose first")
  near(values[1][1][2][1], 3, 1e-6, "transpose second")
  assert_true(tfa.image.TransposeImage == tfa.image.transpose_image)
end)

test("rotate90 rotates counterclockwise", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "rotate90_input")
  local output = tfa.image.rotate90(graph, input, { name = "rotate90" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 2, 1e-6, "rotate90 first")
  near(values[1][2][2][1], 3, 1e-6, "rotate90 last")
  assert_true(tfa.image.Rotate90 == tfa.image.rotate90)
end)

test("rotate180 flips both axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "rotate180_input")
  local output = tfa.image.rotate180(graph, input, { name = "rotate180" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 4, 1e-6, "rotate180 first")
  near(values[1][2][2][1], 1, 1e-6, "rotate180 last")
  assert_true(tfa.image.Rotate180 == tfa.image.rotate180)
end)

test("rotate270 rotates clockwise", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "rotate270_input")
  local output = tfa.image.rotate270(graph, input, { name = "rotate270" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 3, 1e-6, "rotate270 first")
  near(values[1][2][2][1], 2, 1e-6, "rotate270 last")
  assert_true(tfa.image.Rotate270 == tfa.image.rotate270)
end)

test("random_rotate90 supports a fixed quarter turn", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "random_rotate90_input")
  local output = tfa.image.random_rotate90(graph, input,
    { k = 1, name = "random_rotate90" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 2, 1e-6, "random rotate90 first")
  near(values[1][2][2][1], 3, 1e-6, "random rotate90 last")
  assert_true(tfa.image.RandomRotate90 == tfa.image.random_rotate90)
end)

test("add merge layer sums inputs", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 1, 2 }, "add_left", "float32")
  local right = tf.constant(graph, { 3, 4 }, "add_right", "float32")
  local output = tfa.layers.add(graph, { left, right }, { name = "add_layer" })
  local values = run(graph, {}, output)
  near(values[1], 4, 1e-6, "add first")
  near(values[2], 6, 1e-6, "add second")
  assert_true(tfa.layers.Add == tfa.layers.add)
end)

test("subtract merge layer differences inputs", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 5, 7 }, "subtract_left", "float32")
  local right = tf.constant(graph, { 3, 4 }, "subtract_right", "float32")
  local output = tfa.layers.subtract(graph, { left, right },
    { name = "subtract_layer" })
  local values = run(graph, {}, output)
  near(values[1], 2, 1e-6, "subtract first")
  near(values[2], 3, 1e-6, "subtract second")
  assert_true(tfa.layers.Subtract == tfa.layers.subtract)
end)

test("multiply merge layer multiplies inputs", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 2, 3 }, "multiply_left", "float32")
  local right = tf.constant(graph, { 4, 5 }, "multiply_right", "float32")
  local output = tfa.layers.multiply(graph, { left, right },
    { name = "multiply_layer" })
  local values = run(graph, {}, output)
  near(values[1], 8, 1e-6, "multiply first")
  near(values[2], 15, 1e-6, "multiply second")
  assert_true(tfa.layers.Multiply == tfa.layers.multiply)
end)

test("average merge layer computes the mean", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 2, 4 }, "average_left", "float32")
  local right = tf.constant(graph, { 4, 8 }, "average_right", "float32")
  local output = tfa.layers.average(graph, { left, right },
    { name = "average_layer" })
  local values = run(graph, {}, output)
  near(values[1], 3, 1e-6, "average first")
  near(values[2], 6, 1e-6, "average second")
  assert_true(tfa.layers.Average == tfa.layers.average)
end)

test("concatenate merge layer joins inputs", function()
  local graph = tf.Graph.new()
  local left = tf.constant(graph, { 1, 2 }, "concat_left", "float32")
  local right = tf.constant(graph, { 3, 4 }, "concat_right", "float32")
  local output = tfa.layers.concatenate(graph, { left, right },
    { name = "concat_layer" })
  local values = run(graph, {}, output)
  near(values[1], 1, 1e-6, "concat first")
  near(values[4], 4, 1e-6, "concat last")
  assert_true(tfa.layers.Concatenate == tfa.layers.concatenate)
end)

test("rgb_to_ycbcr converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "ycbcr_input")
  local output = tfa.image.rgb_to_ycbcr(graph, input, "ycbcr")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 0.299, 1e-6, "YCbCr Y")
  near(values[2], -0.168736, 1e-6, "YCbCr Cb")
  near(values[3], 0.5, 1e-6, "YCbCr Cr")
  assert_true(tfa.image.RGBToYCbCr == tfa.image.rgb_to_ycbcr)
end)

test("ycbcr_to_rgb reconstructs primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "ycbcr_rgb_input")
  local output = tfa.image.ycbcr_to_rgb(graph, input, "ycbcr_rgb")
  local values = run(graph, { [input] = { { { { 0.299, -0.168736, 0.5 } } } } },
    output)[1][1][1]
  near(values[1], 1, 1e-5, "YCbCr red")
  near(values[2], 0, 1e-5, "YCbCr green")
  near(values[3], 0, 1e-5, "YCbCr blue")
  assert_true(tfa.image.YCbCrToRGB == tfa.image.ycbcr_to_rgb)
end)

test("rgb_to_ypbpr converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "ypbpr_input")
  local output = tfa.image.rgb_to_ypbpr(graph, input, "ypbpr")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 0.299, 1e-6, "YPbPr Y")
  near(values[2], -0.168736, 1e-6, "YPbPr Pb")
  near(values[3], 0.5, 1e-6, "YPbPr Pr")
  assert_true(tfa.image.RGBToYPbPr == tfa.image.rgb_to_ypbpr)
end)

test("rgb_to_xyz converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "xyz_input")
  local output = tfa.image.rgb_to_xyz(graph, input, "xyz")
  local values = run(graph, { [input] = { { { { 1, 0, 0 } } } } }, output)[1]
    [1][1]
  near(values[1], 0.4124564, 1e-6, "XYZ X")
  near(values[2], 0.2126729, 1e-6, "XYZ Y")
  near(values[3], 0.0193339, 1e-6, "XYZ Z")
  assert_true(tfa.image.RGBToXYZ == tfa.image.rgb_to_xyz)
end)

test("xyz_to_rgb reconstructs primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 3 },
    "xyz_rgb_input")
  local output = tfa.image.xyz_to_rgb(graph, input, "xyz_rgb")
  local values = run(graph, {
    [input] = { { { { 0.4124564, 0.2126729, 0.0193339 } } } },
  }, output)[1][1][1]
  near(values[1], 1, 1e-5, "XYZ red")
  near(values[2], 0, 1e-5, "XYZ green")
  near(values[3], 0, 1e-5, "XYZ blue")
  assert_true(tfa.image.XYZToRGB == tfa.image.xyz_to_rgb)
end)

test("add_gaussian_noise is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "gaussian_noise_input", "float32")
  local output = tfa.image.add_gaussian_noise(graph, input, 0.1,
    { input_shape = { 1, 2, 2, 1 }, training = false,
      name = "gaussian_noise" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "gaussian noise first")
  near(values[1][2][2][1], 4, 1e-6, "gaussian noise last")
  assert_true(tfa.image.AddGaussianNoise == tfa.image.add_gaussian_noise)
end)

test("salt_and_pepper_noise is identity for zero amount", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "salt_pepper_input", "float32")
  local output = tfa.image.salt_and_pepper_noise(graph, input, 0,
    { input_shape = { 1, 2, 2, 1 }, name = "salt_pepper" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "salt pepper first")
  near(values[1][2][2][1], 4, 1e-6, "salt pepper last")
  assert_true(tfa.image.SaltAndPepperNoise ==
    tfa.image.salt_and_pepper_noise)
end)

test("speckle_noise is identity for zero stddev", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "speckle_input", "float32")
  local output = tfa.image.speckle_noise(graph, input, 0,
    { input_shape = { 1, 2, 2, 1 }, name = "speckle" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "speckle first")
  near(values[1][2][2][1], 4, 1e-6, "speckle last")
  assert_true(tfa.image.SpeckleNoise == tfa.image.speckle_noise)
end)

test("poisson_noise is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "poisson_noise_input", "float32")
  local output = tfa.image.poisson_noise(graph, input,
    { input_shape = { 1, 2, 2, 1 }, training = false,
      name = "poisson_noise" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "poisson noise first")
  near(values[1][2][2][1], 4, 1e-6, "poisson noise last")
  assert_true(tfa.image.PoissonNoise == tfa.image.poisson_noise)
end)

test("contrast_stretch scales values to the unit range", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "stretch_input")
  local output = tfa.image.contrast_stretch(graph, input,
    { input_shape = { 1, 2, 2, 1 }, name = "stretch" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 0, 1e-6, "stretch minimum")
  near(values[1][2][2][1], 1, 1e-6, "stretch maximum")
  near(values[1][1][2][1], 1 / 3, 1e-6, "stretch middle")
  assert_true(tfa.image.ContrastStretch == tfa.image.contrast_stretch)
end)

test("crf_unary_score gathers tag scores", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } }, "unary_inputs",
    "float32")
  local tags = tf.constant(graph, { { 0, 1 } }, "unary_tags", "int32")
  local lengths = tf.constant(graph, { 2 }, "unary_lengths", "int32")
  local output = tfa.text.crf_unary_score(graph, tags, lengths, inputs,
    { input_shape = { 1, 2, 2 }, name = "unary" })
  local value = run(graph, {}, output)
  near(value[1], 3, 1e-6, "CRF unary score")
end)

test("crf_binary_score sums transitions", function()
  local graph = tf.Graph.new()
  local tags = tf.constant(graph, { { 0, 1 } }, "binary_tags", "int32")
  local lengths = tf.constant(graph, { 2 }, "binary_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 1 }, { 2, 3 } },
    "binary_transition", "float32")
  local output = tfa.text.crf_binary_score(graph, tags, lengths, transition,
    { input_shape = { 1, 2 }, name = "binary" })
  local value = run(graph, {}, output)
  near(value[1], 1, 1e-6, "CRF binary score")
end)

test("crf_sequence_score combines unary and binary scores", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } },
    "sequence_inputs", "float32")
  local tags = tf.constant(graph, { { 0, 1 } }, "sequence_tags", "int32")
  local lengths = tf.constant(graph, { 2 }, "sequence_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 1 }, { 2, 3 } },
    "sequence_transition", "float32")
  local output = tfa.text.crf_sequence_score(graph, inputs, tags, lengths,
    transition, { input_shape = { 1, 2, 2 }, name = "sequence" })
  local value = run(graph, {}, output)
  near(value[1], 4, 1e-6, "CRF sequence score")
end)

test("crf_log_likelihood subtracts the log partition", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } },
    "likelihood_inputs", "float32")
  local tags = tf.constant(graph, { { 0, 1 } }, "likelihood_tags", "int32")
  local lengths = tf.constant(graph, { 2 }, "likelihood_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 0 }, { 0, 0 } },
    "likelihood_transition", "float32")
  local output = tfa.text.crf_log_likelihood(graph, inputs, tags, lengths,
    transition, { input_shape = { 1, 2, 2 }, name = "likelihood" })
  local value = run(graph, {}, output)
  local log_z = math.log(math.exp(1) + 1) + math.log(1 + math.exp(2))
  near(value[1], 3 - log_z, 1e-5, "CRF log likelihood")
end)

test("crf_decode returns the best tag path", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } },
    "decode_inputs", "float32")
  local lengths = tf.constant(graph, { 2 }, "decode_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 0 }, { 0, 0 } },
    "decode_transition", "float32")
  local decoded, score = tfa.text.crf_decode(graph, inputs, transition,
    lengths, { input_shape = { 1, 2, 2 }, name = "decode" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { decoded, score })
  local tags = values[1]:totable()
  near(tags[1][1], 0, 0, "CRF decode first")
  near(tags[1][2], 1, 0, "CRF decode second")
  near(values[2]:totable()[1], 3, 1e-6, "CRF decode score")
  session:close()
end)

test("spatial_dropout1d is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2 }, { 3, 4 } } },
    "spatial1d_input", "float32")
  local output = tfa.layers.spatial_dropout1d(graph, input,
    { input_shape = { 1, 2, 2 }, training = false, name = "spatial1d" })
  local values = run(graph, {}, output)
  near(values[1][1][1], 1, 1e-6, "spatial1d first")
  near(values[1][2][2], 4, 1e-6, "spatial1d last")
  assert_true(tfa.layers.SpatialDropout1D == tfa.layers.spatial_dropout1d)
end)

test("spatial_dropout2d masks feature maps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 1 }, { 2, 2 } },
    { { 3, 3 }, { 4, 4 } } } }, "spatial2d_input", "float32")
  local output = tfa.layers.spatial_dropout2d(graph, input,
    { input_shape = { 1, 2, 2, 2 }, rate = 0.5, seed = 1,
      name = "spatial2d" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 2)
  assert_eq(#values[1][1], 2)
  assert_eq(#values[1][1][1], 2)
  assert_true(values[1][1][1][1] == 0 or
    math.abs(values[1][1][1][1] - 2) < 1e-6, "spatial2d scale")
  assert_true(tfa.layers.SpatialDropout2D == tfa.layers.spatial_dropout2d)
end)

test("spatial_dropout3d is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, "spatial3d_input", "float32")
  local output = tfa.layers.spatial_dropout3d(graph, input,
    { input_shape = { 1, 1, 2, 2, 1 }, training = false, name = "spatial3d" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1][1], 1, 1e-6, "spatial3d first")
  near(values[1][1][2][2][1], 4, 1e-6, "spatial3d last")
  assert_true(tfa.layers.SpatialDropout3D == tfa.layers.spatial_dropout3d)
end)

test("spatial_dropout generic supports explicit rank", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "spatial_input", "float32")
  local output = tfa.layers.spatial_dropout(graph, input,
    { input_shape = { 1, 2, 2, 1 }, rank = 2, training = false,
      name = "spatial" })
  local values = run(graph, {}, output)
  near(values[1][2][2][1], 4, 1e-6, "spatial generic")
  assert_true(tfa.layers.SpatialDropout == tfa.layers.spatial_dropout)
end)

test("alpha_dropout is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "alpha_input", "float32")
  local output = tfa.layers.alpha_dropout(graph, input,
    { input_shape = { 1, 2, 2, 1 }, training = false, name = "alpha" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "alpha first")
  near(values[1][2][2][1], 4, 1e-6, "alpha last")
  assert_true(tfa.layers.AlphaDropout == tfa.layers.alpha_dropout)
end)

test("min_norm scales rows up to the minimum", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "min_norm_input")
  local output = tfa.constraints.min_norm(graph, input, 1,
    { axis = 1, name = "min_norm" })
  local values = run(graph, { [input] = { { 0.3, 0.4 } } }, output)
  near(values[1][1], 0.6, 1e-6, "min norm first")
  near(values[1][2], 0.8, 1e-6, "min norm second")
end)

test("max_abs clips absolute values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "max_abs_input")
  local output = tfa.constraints.max_abs(graph, input, 2, { name = "max_abs" })
  local values = run(graph, { [input] = { { 3, -4 } } }, output)
  near(values[1][1], 2, 1e-6, "max abs positive")
  near(values[1][2], -2, 1e-6, "max abs negative")
end)

test("non_pos clips positive values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "non_pos_input")
  local output = tfa.constraints.non_pos(graph, input, { name = "non_pos" })
  local values = run(graph, { [input] = { -2, 3 } }, output)
  near(values[1], -2, 1e-6, "non pos negative")
  near(values[2], 0, 1e-6, "non pos positive")
end)

test("clip bounds weights to an interval", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "clip_input")
  local output = tfa.constraints.clip(graph, input, -1, 1,
    { name = "clip" })
  local values = run(graph, { [input] = { -3, 2 } }, output)
  near(values[1], -1, 1e-6, "clip low")
  near(values[2], 1, 1e-6, "clip high")
end)

test("project_l2_ball projects norms onto a radius", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 },
    "project_ball_input")
  local output = tfa.constraints.project_l2_ball(graph, input, 2,
    { axis = 1, name = "project_ball" })
  local values = run(graph, { [input] = { { 3, 4 } } }, output)
  near(values[1][1], 1.2, 1e-6, "ball first")
  near(values[1][2], 1.6, 1e-6, "ball second")
end)

test("crf_log_norm returns the log partition", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } },
    "log_norm_inputs", "float32")
  local lengths = tf.constant(graph, { 2 }, "log_norm_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 0 }, { 0, 0 } },
    "log_norm_transition", "float32")
  local output = tfa.text.crf_log_norm(graph, inputs, lengths, transition,
    { input_shape = { 1, 2, 2 }, name = "log_norm" })
  local value = run(graph, {}, output)
  local expected = math.log(math.exp(1) + 1) + math.log(1 + math.exp(2))
  near(value[1], expected, 1e-5, "CRF log norm")
end)

test("sequence_mask masks positions beyond lengths", function()
  local graph = tf.Graph.new()
  local lengths = tf.constant(graph, { 2, 1 }, "mask_lengths", "int32")
  local output = tfa.text.sequence_mask(graph, lengths, 3, { name = "mask" })
  local values = run(graph, {}, output)
  assert_true(values[1][1] and values[1][2] and not values[1][3],
    "sequence mask first row")
  assert_true(values[2][1] and not values[2][2] and not values[2][3],
    "sequence mask second row")
end)

test("reverse_sequence reverses variable lengths", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 }, { 4, 5, 6 } },
    "reverse_input", "float32")
  local lengths = tf.constant(graph, { 2, 3 }, "reverse_lengths", "int32")
  local output = tfa.text.reverse_sequence(graph, input, lengths,
    { name = "reverse_sequence" })
  local values = run(graph, {}, output)
  near(values[1][1], 2, 1e-6, "reverse first")
  near(values[1][3], 3, 1e-6, "reverse first tail")
  near(values[2][1], 6, 1e-6, "reverse second")
  near(values[2][3], 4, 1e-6, "reverse second tail")
end)

test("pad_sequences pads short sequences", function()
  local padded = tfa.text.pad_sequences({ { 1, 2 }, { 3 } }, 3)
  local graph = tf.Graph.new()
  local output = tf.constant(graph, padded, "padded_sequences", "float32")
  local values = run(graph, {}, output)
  near(values[1][1], 1, 1e-6, "pad first")
  near(values[1][3], 0, 1e-6, "pad first tail")
  near(values[2][1], 3, 1e-6, "pad second")
  near(values[2][2], 0, 1e-6, "pad second padding")
end)

test("crf_constrained_decode enforces allowed transitions", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 1, 0 }, { 0, 2 } } },
    "constrained_inputs", "float32")
  local lengths = tf.constant(graph, { 2 }, "constrained_lengths", "int32")
  local transition = tf.constant(graph, { { 0, 0 }, { 0, 0 } },
    "constrained_transition", "float32")
  local decoded, score = tfa.text.crf_constrained_decode(graph, inputs,
    transition, { { true, false }, { true, true } }, lengths,
    { input_shape = { 1, 2, 2 }, name = "constrained" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { decoded, score })
  local tags = values[1]:totable()
  near(tags[1][1], 1, 0, "constrained first")
  near(tags[1][2], 1, 0, "constrained second")
  near(values[2]:totable()[1], 2, 1e-6, "constrained score")
  session:close()
end)

test("center_crop extracts the centered window", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "center_crop_input")
  local output = tfa.layers.center_crop(graph, input, 2, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "center_crop" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)
  near(values[1][1][1][1], 6, 1e-6, "center crop first")
  near(values[1][2][2][1], 11, 1e-6, "center crop last")
  assert_true(tfa.layers.CenterCrop == tfa.layers.center_crop)
end)

test("random_crop layer can return the full image", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "random_crop_layer_input")
  local output = tfa.layers.random_crop(graph, input, 2, 2,
    { input_shape = { 1, 2, 2, 1 }, seed = 1, name = "random_crop_layer" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 1, 1e-6, "random crop first")
  near(values[1][2][2][1], 4, 1e-6, "random crop last")
  assert_true(tfa.layers.RandomCrop == tfa.layers.random_crop)
end)

test("random_flip layer is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "random_flip_layer_input", "float32")
  local output = tfa.layers.random_flip(graph, input,
    { input_shape = { 1, 2, 2, 1 }, training = false,
      name = "random_flip_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "random flip first")
  near(values[1][2][2][1], 4, 1e-6, "random flip last")
  assert_true(tfa.layers.RandomFlip == tfa.layers.random_flip)
end)

test("resizing layer performs bilinear resize", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 4, 1 },
    "resizing_input")
  local output = tfa.layers.resizing(graph, input, 2, 2,
    { input_shape = { 1, 4, 4, 1 }, half_pixel_centers = false,
      name = "resizing" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } } }, output)
  assert_eq(#values[1], 2)
  near(values[1][1][1][1], 1, 1e-6, "resizing first")
  assert_true(tfa.layers.Resizing == tfa.layers.resizing)
end)

test("random_rotation layer supports a fixed angle", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "random_rotation_layer_input")
  local output = tfa.layers.random_rotation(graph, input,
    { input_shape = { 1, 2, 2, 1 }, min_angle = 0, max_angle = 0,
      name = "random_rotation_layer" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1][1][1], 1, 1e-6, "random rotation first")
  near(values[1][2][2][1], 4, 1e-6, "random rotation last")
  assert_true(tfa.layers.RandomRotation == tfa.layers.random_rotation)
end)

test("CRF layer returns decoded paths and potentials", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "crf_layer_input", "float32")
  local layer = tfa.layers.crf(graph, input, 2,
    { input_shape = { 1, 2, 2 }, name = "crf_layer" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.decoded, layer.potentials,
    layer.sequence_lengths, layer.chain_kernel.read })
  assert_eq(table.concat(values[1]:shape(), ","), "1,2")
  assert_eq(table.concat(values[2]:shape(), ","), "1,2,2")
  near(values[3]:totable()[1], 2, 0, "CRF layer length")
  assert_eq(table.concat(values[4]:shape(), ","), "2,2")
  assert_true(values[1]:totable()[1][1] >= 0 and
    values[1]:totable()[1][1] < 2, "CRF layer tag")
  assert_true(tfa.layers.CRF == tfa.layers.crf)
  session:close()
end)

test("random_brightness layer is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "brightness_layer_input", "float32")
  local output = tfa.layers.random_brightness(graph, input, 0.1,
    { input_shape = { 1, 2, 2, 1 }, training = false,
      name = "brightness_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "brightness layer first")
  near(values[1][2][2][1], 4, 1e-6, "brightness layer last")
  assert_true(tfa.layers.RandomBrightness == tfa.layers.random_brightness)
end)

test("random_contrast layer is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "contrast_layer_input", "float32")
  local output = tfa.layers.random_contrast(graph, input, 0.8, 1.2,
    { input_shape = { 1, 2, 2, 1 }, training = false,
      name = "contrast_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "contrast layer first")
  near(values[1][2][2][1], 4, 1e-6, "contrast layer last")
  assert_true(tfa.layers.RandomContrast == tfa.layers.random_contrast)
end)

test("random_saturation layer is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } },
    "saturation_layer_input", "float32")
  local output = tfa.layers.random_saturation(graph, input, 0.8, 1.2,
    { input_shape = { 1, 1, 1, 3 }, training = false,
      name = "saturation_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "saturation layer red")
  near(values[1][1][1][2], 0, 1e-6, "saturation layer green")
  assert_true(tfa.layers.RandomSaturation == tfa.layers.random_saturation)
end)

test("random_hue layer is identity in inference mode", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } },
    "hue_layer_input", "float32")
  local output = tfa.layers.random_hue(graph, input, 0.1,
    { input_shape = { 1, 1, 1, 3 }, training = false, name = "hue_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "hue layer red")
  near(values[1][1][1][2], 0, 1e-6, "hue layer green")
  assert_true(tfa.layers.RandomHue == tfa.layers.random_hue)
end)

test("random_translation layer supports a zero offset", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "translation_layer_input", "float32")
  local output = tfa.layers.random_translation(graph, input,
    { input_shape = { 1, 2, 2, 1 }, max_dx = 0, max_dy = 0,
      name = "translation_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "translation layer first")
  near(values[1][2][2][1], 4, 1e-6, "translation layer last")
  assert_true(tfa.layers.RandomTranslation == tfa.layers.random_translation)
end)

test("random_shear layer supports a zero level", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "shear_layer_input", "float32")
  local output = tfa.layers.random_shear(graph, input,
    { input_shape = { 1, 2, 2, 1 }, max_shear = 0, name = "shear_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "shear layer first")
  near(values[1][2][2][1], 4, 1e-6, "shear layer last")
  assert_true(tfa.layers.RandomShear == tfa.layers.random_shear)
end)

test("random_gamma layer supports a fixed gamma", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "gamma_layer_input", "float32")
  local output = tfa.layers.random_gamma(graph, input,
    { min_gamma = 1, max_gamma = 1, name = "gamma_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "gamma layer first")
  near(values[1][2][2][1], 4, 1e-6, "gamma layer last")
  assert_true(tfa.layers.RandomGamma == tfa.layers.random_gamma)
end)

test("random_invert layer is identity at zero probability", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } }, "invert_layer_input", "float32")
  local output = tfa.layers.random_invert(graph, input,
    { probability = 0, name = "invert_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "invert layer first")
  near(values[1][2][2][1], 4, 1e-6, "invert layer last")
  assert_true(tfa.layers.RandomInvert == tfa.layers.random_invert)
end)

test("random_solarize layer preserves values below threshold", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.1 }, { 0.2 } },
    { { 0.3 }, { 0.4 } } } }, "solarize_layer_input", "float32")
  local output = tfa.layers.random_solarize(graph, input,
    { threshold = 0.9, name = "solarize_layer" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0.1, 1e-6, "solarize layer first")
  near(values[1][2][2][1], 0.4, 1e-6, "solarize layer last")
  assert_true(tfa.layers.RandomSolarize == tfa.layers.random_solarize)
end)

local function volume_2x2x2()
  local volume, value = {}, 1
  for depth = 1, 2 do
    volume[depth] = {}
    for row = 1, 2 do
      volume[depth][row] = {}
      for column = 1, 2 do
        volume[depth][row][column] = { value }
        value = value + 1
      end
    end
  end
  return volume
end

test("max_pool1d pools sequence windows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 1 }, "max_pool1d_input")
  local output = tfa.layers.max_pool1d(graph, input, 2,
    { input_shape = { 1, 4, 1 }, name = "max_pool1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 } } } },
    output)
  near(values[1][1][1], 2, 1e-6, "max pool1d first")
  near(values[1][2][1], 4, 1e-6, "max pool1d second")
  assert_true(tfa.layers.MaxPool1D == tfa.layers.max_pool1d)
end)

test("avg_pool1d averages sequence windows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 4, 1 }, "avg_pool1d_input")
  local output = tfa.layers.avg_pool1d(graph, input, 2,
    { input_shape = { 1, 4, 1 }, name = "avg_pool1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 } } } },
    output)
  near(values[1][1][1], 1.5, 1e-6, "avg pool1d first")
  near(values[1][2][1], 3.5, 1e-6, "avg pool1d second")
  assert_true(tfa.layers.AvgPool1D == tfa.layers.avg_pool1d)
end)

test("max_pool3d pools volumetric windows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "max_pool3d_input")
  local output = tfa.layers.max_pool3d(graph, input, 2,
    { input_shape = { 1, 2, 2, 2, 1 }, name = "max_pool3d" })
  local values = run(graph, { [input] = { volume_2x2x2() } }, output)
  near(values[1][1][1][1][1], 8, 1e-6, "max pool3d")
  assert_true(tfa.layers.MaxPool3D == tfa.layers.max_pool3d)
end)

test("avg_pool3d averages volumetric windows", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "avg_pool3d_input")
  local output = tfa.layers.avg_pool3d(graph, input, 2,
    { input_shape = { 1, 2, 2, 2, 1 }, name = "avg_pool3d" })
  local values = run(graph, { [input] = { volume_2x2x2() } }, output)
  near(values[1][1][1][1][1], 4.5, 1e-6, "avg pool3d")
  assert_true(tfa.layers.AvgPool3D == tfa.layers.avg_pool3d)
end)

test("global_avg_pool3d averages the volume", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "global_avg3d_input")
  local output = tfa.layers.global_avg_pool3d(graph, input,
    { name = "global_avg3d" })
  local values = run(graph, { [input] = { volume_2x2x2() } }, output)
  near(values[1][1], 4.5, 1e-6, "global avg pool3d")
  assert_true(tfa.layers.GlobalAvgPool3D == tfa.layers.global_avg_pool3d)
end)

local function volume_3x3x3()
  local volume, value = {}, 1
  for depth = 1, 3 do
    volume[depth] = {}
    for row = 1, 3 do
      volume[depth][row] = {}
      for column = 1, 3 do
        volume[depth][row][column] = { value }
        value = value + 1
      end
    end
  end
  return volume
end

test("cropping1d trims sequence borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 1 },
    "cropping1d_input")
  local output = tfa.layers.cropping1d(graph, input, 1,
    { input_shape = { 1, 5, 1 }, name = "cropping1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 },
    { 5 } } } }, output)
  assert_eq(#values[1], 3)
  near(values[1][1][1], 2, 1e-6, "cropping1d first")
  near(values[1][3][1], 4, 1e-6, "cropping1d last")
  assert_true(tfa.layers.Cropping1D == tfa.layers.cropping1d)
end)

test("cropping2d trims image borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "cropping2d_input")
  local output = tfa.layers.cropping2d(graph, input, 1,
    { input_shape = { 1, 3, 3, 1 }, name = "cropping2d" })
  local values = run(graph, { [input] = { {
    { { 1 }, { 2 }, { 3 } },
    { { 4 }, { 5 }, { 6 } },
    { { 7 }, { 8 }, { 9 } },
  } } }, output)
  assert_eq(#values[1], 1)
  near(values[1][1][1][1], 5, 1e-6, "cropping2d center")
  assert_true(tfa.layers.Cropping2D == tfa.layers.cropping2d)
end)

test("cropping3d trims volumetric borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 3, 1 },
    "cropping3d_input")
  local output = tfa.layers.cropping3d(graph, input, 1,
    { input_shape = { 1, 3, 3, 3, 1 }, name = "cropping3d" })
  local values = run(graph, { [input] = { volume_3x3x3() } }, output)
  assert_eq(#values[1], 1)
  near(values[1][1][1][1][1], 14, 1e-6, "cropping3d center")
  assert_true(tfa.layers.Cropping3D == tfa.layers.cropping3d)
end)

test("zero_padding1d pads sequence borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 5, 1 },
    "zero_padding1d_input")
  local output = tfa.layers.zero_padding1d(graph, input, 1,
    { input_shape = { 1, 5, 1 }, name = "zero_padding1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 }, { 4 },
    { 5 } } } }, output)
  assert_eq(#values[1], 7)
  near(values[1][1][1], 0, 1e-6, "zero padding1d border")
  near(values[1][2][1], 1, 1e-6, "zero padding1d first")
  assert_true(tfa.layers.ZeroPadding1D == tfa.layers.zero_padding1d)
end)

test("zero_padding3d pads volumetric borders", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 1, 1, 1, 1 },
    "zero_padding3d_input")
  local output = tfa.layers.zero_padding3d(graph, input, 1,
    { input_shape = { 1, 1, 1, 1, 1 }, name = "zero_padding3d" })
  local values = run(graph, { [input] = { { { { { 1 } } } } } }, output)
  assert_eq(#values[1], 3)
  assert_eq(#values[1][1], 3)
  assert_eq(#values[1][1][1], 3)
  near(values[1][1][1][1][1], 0, 1e-6, "zero padding3d border")
  near(values[1][2][2][2][1], 1, 1e-6, "zero padding3d center")
  assert_true(tfa.layers.ZeroPadding3D == tfa.layers.zero_padding3d)
end)

test("clip_by_norm scales gradients by norm", function()
  local graph = tf.Graph.new()
  local gradient = tf.constant(graph, { 3, 4 }, "clip_gradient", "float32")
  local clipped, norm = tfa.optimizers.clip_by_norm(graph, gradient, 2,
    { name = "clip_norm" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { clipped, norm })
  near(values[1]:totable()[1], 1.2, 1e-6, "clip norm first")
  near(values[1]:totable()[2], 1.6, 1e-6, "clip norm second")
  near(values[2]:totable(), 5, 1e-6, "clip norm value")
  session:close()
end)

test("clip_by_global_norm scales gradient lists", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 3, 0 }, "global_first", "float32")
  local second = tf.constant(graph, { 0, 4 }, "global_second", "float32")
  local clipped, norm = tfa.optimizers.clip_by_global_norm(graph,
    { first, second }, 2, { name = "clip_global" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { clipped[1], clipped[2], norm })
  near(values[1]:totable()[1], 1.2, 1e-6, "global clip first")
  near(values[2]:totable()[2], 1.6, 1e-6, "global clip second")
  near(values[3]:totable(), 5, 1e-6, "global norm")
  session:close()
end)

test("exponential_moving_average tracks variables", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { { 2 } }, "ema_variable",
    { dtype = "float32" })
  local state = tfa.optimizers.exponential_moving_average(graph, { variable },
    0.9, { name = "ema" })
  local session = tf.Session.new(graph)
  session:run({}, {}, { variable.initializer })
  session:run({}, {}, state.initializers)
  session:run({}, {}, state.updates)
  local value = session:run({}, { state.averages[1].read })[1]:totable()[1][1]
  near(value, 2, 1e-6, "EMA value")
  session:close()
end)

test("gradient_accumulation averages accumulated gradients", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { { 1 }, { 2 } }, "accum_variable",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 1 }, { 2 } }, "accum_gradient",
    "float32")
  local state = tfa.optimizers.gradient_accumulation(graph, { variable },
    { gradient }, 2, { name = "accumulation" })
  local session = tf.Session.new(graph)
  session:run({}, {}, state.initializers)
  session:run({}, {}, state.accumulate)
  local values = session:run({}, { state.gradients[1] })[1]:totable()
  near(values[1][1], 0.5, 1e-6, "accumulation first")
  near(values[2][1], 1, 1e-6, "accumulation second")
  session:close()
end)

test("apply_gradients applies supplied gradients", function()
  local graph = tf.Graph.new()
  local variable = tf.variable(graph, { { 1 } }, "apply_variable",
    { dtype = "float32" })
  local gradient = tf.constant(graph, { { 0.1 } }, "apply_gradient",
    "float32")
  local targets, gradients, state = tfa.optimizers.apply_gradients(graph,
    { variable }, { gradient }, { kind = "sgd", learning_rate = 0.1,
      name = "apply" })
  assert_eq(#gradients, 1)
  local session = tf.Session.new(graph)
  local initializers = { variable.initializer }
  for _, initializer in ipairs(state.initializers or {}) do
    initializers[#initializers + 1] = initializer
  end
  session:run({}, {}, initializers)
  session:run({}, {}, targets)
  local value = session:run({}, { variable.read })[1]:totable()[1][1]
  near(value, 0.99, 1e-6, "apply gradients value")
  session:close()
end)

test("global_avg_pool1d averages sequence axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 1 },
    "global_avg1d_input")
  local output = tfa.layers.global_avg_pool1d(graph, input,
    { input_shape = { 1, 3, 1 }, name = "global_avg1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 } } } }, output)
  near(values[1][1], 2, 1e-6, "global avg1d")
  assert_true(tfa.layers.GlobalAvgPool1D == tfa.layers.global_avg_pool1d)
end)

test("global_max_pool1d maximizes sequence axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 1 },
    "global_max1d_input")
  local output = tfa.layers.global_max_pool1d(graph, input,
    { input_shape = { 1, 3, 1 }, name = "global_max1d" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 } } } }, output)
  near(values[1][1], 3, 1e-6, "global max1d")
  assert_true(tfa.layers.GlobalMaxPool1D == tfa.layers.global_max_pool1d)
end)

test("global_max_pool3d maximizes volume axes", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 2, 1 },
    "global_max3d_input")
  local output = tfa.layers.global_max_pool3d(graph, input,
    { input_shape = { 1, 2, 2, 2, 1 }, name = "global_max3d" })
  local values = run(graph, { [input] = { volume_2x2x2() } }, output)
  near(values[1][1], 8, 1e-6, "global max3d")
  assert_true(tfa.layers.GlobalMaxPool3D == tfa.layers.global_max_pool3d)
end)

test("global_avg_pool infers rank from the input", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 3, 1 },
    "global_avg_input")
  local output = tfa.layers.global_avg_pool(graph, input,
    { input_shape = { 1, 3, 1 }, rank = 3, name = "global_avg" })
  local values = run(graph, { [input] = { { { 1 }, { 2 }, { 3 } } } }, output)
  near(values[1][1], 2, 1e-6, "global avg")
  assert_true(tfa.layers.GlobalAvgPool == tfa.layers.global_avg_pool)
end)

test("global_max_pool supports rank-4 inputs", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 },
    "global_max_input")
  local output = tfa.layers.global_max_pool(graph, input,
    { input_shape = { 1, 2, 2, 1 }, rank = 4, name = "global_max" })
  local values = run(graph, { [input] = { { { { 1 }, { 2 } },
    { { 3 }, { 4 } } } } }, output)
  near(values[1][1], 4, 1e-6, "global max")
  assert_true(tfa.layers.GlobalMaxPool == tfa.layers.global_max_pool)
end)

test("mse computes the image mean squared error", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "mse_first", "float32")
  local second = tf.constant(graph, { 0.5, 0.5 }, "mse_second", "float32")
  local output = tfa.image.mse(graph, first, second, { name = "image_mse" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "image MSE")
  assert_true(tfa.image.MSE == tfa.image.mse)
end)

test("psnr converts mse to decibels", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "psnr_first", "float32")
  local second = tf.constant(graph, { 0.5, 0.5 }, "psnr_second", "float32")
  local output = tfa.image.psnr(graph, first, second, { name = "image_psnr" })
  local value = run(graph, {}, output)
  near(value, 20 * math.log(2) / math.log(10), 1e-6, "image PSNR")
  assert_true(tfa.image.PSNR == tfa.image.psnr)
end)

test("ssim is one for identical images", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "ssim_first", "float32")
  local second = tf.constant(graph, { 0, 1 }, "ssim_second", "float32")
  local output = tfa.image.ssim(graph, first, second, { name = "image_ssim" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "image SSIM")
  assert_true(tfa.image.SSIM == tfa.image.ssim)
end)

test("uqi is one for identical images", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "uqi_first", "float32")
  local second = tf.constant(graph, { 0, 1 }, "uqi_second", "float32")
  local output = tfa.image.uqi(graph, first, second, { name = "image_uqi" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "image UQI")
  assert_true(tfa.image.UQI == tfa.image.uqi)
end)

test("ncc measures normalized correlation", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "ncc_first", "float32")
  local second = tf.constant(graph, { 1, 0 }, "ncc_second", "float32")
  local output = tfa.image.ncc(graph, first, second, { name = "image_ncc" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "image NCC")
  assert_true(tfa.image.NCC == tfa.image.ncc)
end)

test("max_error reports the largest absolute error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "max_error_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "max_error_predictions")
  local output = tfa.metrics.max_error(graph, labels, predictions,
    { name = "max_error" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 2, 1e-6, "max error")
  assert_true(tfa.metrics.MaxError == tfa.metrics.max_error)
end)

test("median_absolute_error reports the median error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "median_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "median_predictions")
  local output = tfa.metrics.median_absolute_error(graph, labels, predictions,
    { input_shape = { 3 }, name = "median_error" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 1, 1e-6, "median absolute error")
  assert_true(tfa.metrics.MedianAbsoluteError ==
    tfa.metrics.median_absolute_error)
end)

test("explained_variance compares residual variance", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "variance_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "variance_predictions")
  local output = tfa.metrics.explained_variance(graph, labels, predictions,
    { name = "explained_variance" })
  local value = run(graph, { [labels] = { 1, 2, 4 },
    [predictions] = { 1, 1, 2 } }, output)
  near(value, 4 / 7, 1e-6, "explained variance")
  assert_true(tfa.metrics.ExplainedVariance ==
    tfa.metrics.explained_variance)
end)

test("mean_poisson_deviance measures count error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "poisson_dev_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "poisson_dev_predictions")
  local output = tfa.metrics.mean_poisson_deviance(graph, labels, predictions,
    { name = "poisson_deviance" })
  local value = run(graph, { [labels] = { 1, 2 },
    [predictions] = { 2, 3 } }, output)
  near(value, 0.4959227, 1e-6, "Poisson deviance")
  assert_true(tfa.metrics.MeanPoissonDeviance ==
    tfa.metrics.mean_poisson_deviance)
end)

test("mean_gamma_deviance measures relative error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "gamma_dev_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "gamma_dev_predictions")
  local output = tfa.metrics.mean_gamma_deviance(graph, labels, predictions,
    { name = "gamma_deviance" })
  local value = run(graph, { [labels] = { 2, 4 },
    [predictions] = { 4, 2 } }, output)
  near(value, 0.5, 1e-6, "Gamma deviance")
  assert_true(tfa.metrics.MeanGammaDeviance ==
    tfa.metrics.mean_gamma_deviance)
end)

test("mse metric measures image error", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "image_mse_labels", "float32")
  local predictions = tf.constant(graph, { 0.5, 0.5 },
    "image_mse_predictions", "float32")
  local output = tfa.metrics.mse(graph, labels, predictions,
    { name = "image_mse_metric" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "image MSE metric")
  assert_true(tfa.metrics.MSE == tfa.metrics.mse)
end)

test("psnr metric measures peak signal-to-noise ratio", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "image_psnr_labels", "float32")
  local predictions = tf.constant(graph, { 0.5, 0.5 },
    "image_psnr_predictions", "float32")
  local output = tfa.metrics.psnr(graph, labels, predictions,
    { name = "image_psnr_metric" })
  local value = run(graph, {}, output)
  near(value, 20 * math.log(2) / math.log(10), 1e-6, "image PSNR metric")
  assert_true(tfa.metrics.PSNR == tfa.metrics.psnr)
end)

test("ssim metric measures structural similarity", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "image_ssim_labels", "float32")
  local predictions = tf.constant(graph, { 0, 1 },
    "image_ssim_predictions", "float32")
  local output = tfa.metrics.ssim(graph, labels, predictions,
    { name = "image_ssim_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "image SSIM metric")
  assert_true(tfa.metrics.SSIM == tfa.metrics.ssim)
end)

test("uqi metric measures universal quality", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "image_uqi_labels", "float32")
  local predictions = tf.constant(graph, { 0, 1 },
    "image_uqi_predictions", "float32")
  local output = tfa.metrics.uqi(graph, labels, predictions,
    { name = "image_uqi_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "image UQI metric")
  assert_true(tfa.metrics.UQI == tfa.metrics.uqi)
end)

test("ncc metric measures normalized correlation", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "image_ncc_labels", "float32")
  local predictions = tf.constant(graph, { 1, 0 },
    "image_ncc_predictions", "float32")
  local output = tfa.metrics.ncc(graph, labels, predictions,
    { name = "image_ncc_metric" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "image NCC metric")
  assert_true(tfa.metrics.NCC == tfa.metrics.ncc)
end)

test("dense layer projects rank-2 inputs", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3 }, "dense_input")
  local layer = tfa.layers.dense(graph, input, 2,
    { input_shape = { 2, 3 }, name = "dense" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({ [input] = { { 1, 2, 3 }, { 4, 5, 6 } } },
    { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "2,2")
  assert_eq(#layer.variables, 2)
  assert_eq(#layer.initializers, 2)
  assert_true(tfa.layers.Dense == tfa.layers.dense)
  session:close()
end)

test("embedding layer gathers embedding rows", function()
  local graph = tf.Graph.new()
  local ids = tf.constant(graph, { 0, 1 }, "embedding_ids", "int32")
  local layer = tfa.layers.embedding(graph, ids, 3, 2,
    { name = "embedding" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.embeddings.read })
  assert_eq(table.concat(values[1]:shape(), ","), "2,2")
  assert_eq(table.concat(values[2]:shape(), ","), "3,2")
  assert_true(tfa.layers.Embedding == tfa.layers.embedding)
  session:close()
end)

test("activation layer applies named functions", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "activation_input")
  local output = tfa.layers.activation(graph, input,
    { activation = "gelu", name = "activation_layer" })
  local values = run(graph, { [input] = { -1, 0 } }, output)
  near(values[2], 0, 1e-6, "activation zero")
  assert_true(tfa.layers.Activation == tfa.layers.activation)
end)

test("softmax layer normalizes the last axis", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2 }, "softmax_input")
  local output = tfa.layers.softmax(graph, input, { name = "softmax_layer" })
  local values = run(graph, { [input] = { { 1, 1 } } }, output)
  near(values[1][1], 0.5, 1e-6, "softmax first")
  near(values[1][2], 0.5, 1e-6, "softmax second")
  assert_true(tfa.layers.Softmax == tfa.layers.softmax)
end)

test("batch_normalization supports inference statistics", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2, 3 }, "batch_norm_input")
  local layer = tfa.layers.batch_normalization(graph, input,
    { input_shape = { 2, 3 }, training = false, name = "batch_norm" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({ [input] = { { 1, 2, 3 }, { 4, 5, 6 } } },
    { layer.output })[1]:totable()
  near(values[1][1], 1, 1e-4, "batch norm first")
  near(values[2][3], 6, 1e-4, "batch norm last")
  assert_true(tfa.layers.BatchNormalization ==
    tfa.layers.batch_normalization)
  session:close()
end)

local function feature_map_3x3x2()
  local batch, value = {}, 1
  for row = 1, 3 do
    batch[row] = {}
    for column = 1, 3 do
      batch[row][column] = { value, value + 1 }
      value = value + 2
    end
  end
  return { batch }
end

test("conv2d layer produces feature maps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, feature_map_3x3x2(), "conv2d_input",
    "float32")
  local layer = tfa.layers.conv2d(graph, input, 2, 3,
    { input_shape = { 1, 3, 3, 2 }, name = "conv2d" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,2")
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.Conv2D == tfa.layers.conv2d)
  session:close()
end)

test("depthwise_conv2d layer preserves channel count", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, feature_map_3x3x2(), "depthwise_input",
    "float32")
  local layer = tfa.layers.depthwise_conv2d(graph, input, 1, 3,
    { input_shape = { 1, 3, 3, 2 }, name = "depthwise" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,2")
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.DepthwiseConv2D == tfa.layers.depthwise_conv2d)
  session:close()
end)

test("separable_conv2d layer combines depthwise and pointwise", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, feature_map_3x3x2(), "separable_input",
    "float32")
  local layer = tfa.layers.separable_conv2d(graph, input, 2, 3,
    { input_shape = { 1, 3, 3, 2 }, name = "separable" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,2")
  assert_eq(#layer.variables, 3)
  assert_true(tfa.layers.SeparableConv2D == tfa.layers.separable_conv2d)
  session:close()
end)

test("conv2d_transpose layer upsamples feature maps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, feature_map_3x3x2(), "transpose_input",
    "float32")
  local layer = tfa.layers.conv2d_transpose(graph, input, 2, 2,
    { input_shape = { 1, 3, 3, 2 }, strides = 2, name = "transpose" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,6,6,2")
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.Conv2DTranspose == tfa.layers.conv2d_transpose)
  session:close()
end)

test("conv1d layer produces temporal features", function()
  local graph = tf.Graph.new()
  local sequence = {}
  for index = 1, 5 do sequence[index] = { index, index + 1 } end
  local input = tf.constant(graph, { sequence }, "conv1d_input", "float32")
  local layer = tfa.layers.conv1d(graph, input, 2, 3,
    { input_shape = { 1, 5, 2 }, name = "conv1d" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,2")
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.Conv1D == tfa.layers.conv1d)
  session:close()
end)

local function volume_2x2x2x2()
  local volume, value = {}, 1
  for depth = 1, 2 do
    volume[depth] = {}
    for row = 1, 2 do
      volume[depth][row] = {}
      for column = 1, 2 do
        volume[depth][row][column] = { value, value + 1 }
        value = value + 2
      end
    end
  end
  return { volume }
end

test("conv3d layer produces volumetric features", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, volume_2x2x2x2(), "conv3d_input",
    "float32")
  local layer = tfa.layers.conv3d(graph, input, 2, 2,
    { input_shape = { 1, 2, 2, 2, 2 }, name = "conv3d" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,1,1,1,2")
  assert_eq(#layer.variables, 2)
  assert_true(tfa.layers.Conv3D == tfa.layers.conv3d)
  session:close()
end)

test("conv3d_transpose layer upsamples volumes", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, volume_2x2x2x2(), "conv3d_transpose_input",
    "float32")
  local layer = tfa.layers.conv3d_transpose(graph, input, 2, 2,
    { input_shape = { 1, 2, 2, 2, 2 }, strides = 2,
      name = "conv3d_transpose" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,4,4,4,2")
  assert_true(tfa.layers.Conv3DTranspose == tfa.layers.conv3d_transpose)
  session:close()
end)

test("conv1d_transpose layer upsamples sequences", function()
  local graph = tf.Graph.new()
  local sequence = {}
  for index = 1, 3 do sequence[index] = { index, index + 1 } end
  local input = tf.constant(graph, { sequence }, "conv1d_transpose_input",
    "float32")
  local layer = tfa.layers.conv1d_transpose(graph, input, 2, 2,
    { input_shape = { 1, 3, 2 }, strides = 2, name = "conv1d_transpose" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,6,2")
  assert_true(tfa.layers.Conv1DTranspose == tfa.layers.conv1d_transpose)
  session:close()
end)

test("up_sampling1d repeats sequence steps", function()
  local graph = tf.Graph.new()
  local sequence = {}
  for index = 1, 3 do sequence[index] = { index, index + 1 } end
  local input = tf.constant(graph, { sequence }, "up1d_input", "float32")
  local output = tfa.layers.up_sampling1d(graph, input, 2,
    { input_shape = { 1, 3, 2 }, name = "up_sampling1d" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 6)
  near(values[1][1][1], 1, 1e-6, "up1d first")
  near(values[1][2][1], 1, 1e-6, "up1d repeated")
  assert_true(tfa.layers.UpSampling1D == tfa.layers.up_sampling1d)
end)

test("up_sampling3d repeats volume voxels", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, volume_2x2x2x2(), "up3d_input", "float32")
  local output = tfa.layers.up_sampling3d(graph, input, 2,
    { input_shape = { 1, 2, 2, 2, 2 }, name = "up_sampling3d" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  assert_eq(#values[1][1], 4)
  assert_eq(#values[1][1][1], 4)
  near(values[1][1][1][1][1], 1, 1e-6, "up3d first")
  near(values[1][3][1][1][1], 9, 1e-6, "up3d second depth")
  assert_true(tfa.layers.UpSampling3D == tfa.layers.up_sampling3d)
end)

test("solarize inverts values above threshold", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "solarize_input")
  local output = tfa.image.solarize(graph, input,
    { threshold = 0.5, name = "solarize" })
  local values = run(graph, { [input] = { 0.2, 0.8 } }, output)
  near(values[1], 0.2, 1e-6, "solarize low")
  near(values[2], 0.2, 1e-6, "solarize high")
  assert_true(tfa.image.Solarize == tfa.image.solarize)
end)

test("posterize quantizes channels", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "posterize_input")
  local output = tfa.image.posterize(graph, input,
    { bits = 2, name = "posterize" })
  local values = run(graph, { [input] = { 0.2, 0.9 } }, output)
  near(values[1], 0, 1e-6, "posterize low")
  near(values[2], 0.75, 1e-6, "posterize high")
  assert_true(tfa.image.Posterize == tfa.image.posterize)
end)

test("mixup blends two images", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } },
    "mixup_first", "float32")
  local second = tf.constant(graph, { { { { 2 }, { 2 } }, { { 2 }, { 2 } } } },
    "mixup_second", "float32")
  local output = tfa.image.mixup(graph, first, second,
    { lambda = 0.25, name = "mixup" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1.75, 1e-6, "mixup value")
  assert_true(tfa.image.Mixup == tfa.image.mixup)
end)

test("cutmix pastes a source region", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } },
    "cutmix_first", "float32")
  local second = tf.constant(graph, { { { { 2 }, { 2 } }, { { 2 }, { 2 } } } },
    "cutmix_second", "float32")
  local output = tfa.image.cutmix(graph, first, second,
    { box = { 0, 0, 1, 1 }, input_shape = { 1, 2, 2, 1 }, name = "cutmix" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 2, 1e-6, "cutmix pasted")
  near(values[1][1][2][1], 1, 1e-6, "cutmix untouched")
  assert_true(tfa.image.CutMix == tfa.image.cutmix)
end)

test("erase fills a rectangular region", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } },
    "erase_input", "float32")
  local output = tfa.image.erase(graph, input,
    { box = { 0, 0, 1, 1 }, value = 0, input_shape = { 1, 2, 2, 1 },
      name = "erase" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "erase region")
  near(values[1][1][2][1], 1, 1e-6, "erase untouched")
  assert_true(tfa.image.Erase == tfa.image.erase)
end)

test("relu activation clips negative values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "relu_input")
  local output = tfa.activations.relu(graph, input, "relu")
  local values = run(graph, { [input] = { -2, 2 } }, output)
  near(values[1], 0, 1e-6, "relu low")
  near(values[2], 2, 1e-6, "relu high")
end)

test("sigmoid activation maps to probabilities", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1 }, "sigmoid_input")
  local output = tfa.activations.sigmoid(graph, input, "sigmoid")
  local values = run(graph, { [input] = { 0 } }, output)
  near(values[1], 0.5, 1e-6, "sigmoid zero")
end)

test("tanh activation is zero at the origin", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1 }, "tanh_input")
  local output = tfa.activations.tanh(graph, input, "tanh")
  local values = run(graph, { [input] = { 0 } }, output)
  near(values[1], 0, 1e-6, "tanh zero")
end)

test("linear activation preserves values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "linear_input")
  local output = tfa.activations.linear(graph, input, "linear")
  local values = run(graph, { [input] = { -2, 2 } }, output)
  near(values[1], -2, 1e-6, "linear low")
  near(values[2], 2, 1e-6, "linear high")
end)

test("hard_swish activation follows the piecewise curve", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "hard_swish_input")
  local output = tfa.activations.hard_swish(graph, input, "hard_swish")
  local values = run(graph, { [input] = { -2, 2 } }, output)
  near(values[1], -1 / 3, 1e-6, "hard swish low")
  near(values[2], 5 / 3, 1e-6, "hard swish high")
end)

test("gaussian_nll scores standard normal errors", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0 }, "gaussian_labels", "float32")
  local predictions = tf.constant(graph, { 0 }, "gaussian_predictions",
    "float32")
  local output = tfa.losses.gaussian_nll(graph, labels, predictions,
    { name = "gaussian_nll" })
  local value = run(graph, {}, output)
  near(value, 0.5 * math.log(2 * math.pi), 1e-6, "Gaussian NLL")
  assert_true(tfa.losses.GaussianNLL == tfa.losses.gaussian_nll)
end)

test("laplace_nll scores unit-scale errors", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0 }, "laplace_labels", "float32")
  local predictions = tf.constant(graph, { 0 }, "laplace_predictions",
    "float32")
  local output = tfa.losses.laplace_nll(graph, labels, predictions,
    { name = "laplace_nll" })
  local value = run(graph, {}, output)
  near(value, math.log(2), 1e-6, "Laplace NLL")
  assert_true(tfa.losses.LaplaceNLL == tfa.losses.laplace_nll)
end)

test("cauchy_nll scores unit-scale errors", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0 }, "cauchy_labels", "float32")
  local predictions = tf.constant(graph, { 0 }, "cauchy_predictions",
    "float32")
  local output = tfa.losses.cauchy_nll(graph, labels, predictions,
    { name = "cauchy_nll" })
  local value = run(graph, {}, output)
  near(value, math.log(math.pi), 1e-6, "Cauchy NLL")
  assert_true(tfa.losses.CauchyNLL == tfa.losses.cauchy_nll)
end)

test("tweedie deviance is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1 }, "tweedie_labels", "float32")
  local predictions = tf.constant(graph, { 1 }, "tweedie_predictions",
    "float32")
  local output = tfa.losses.tweedie(graph, labels, predictions,
    { power = 1.5, name = "tweedie" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Tweedie deviance")
  assert_true(tfa.losses.Tweedie == tfa.losses.tweedie)
end)

test("gamma deviance is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 2 }, "gamma_loss_labels", "float32")
  local predictions = tf.constant(graph, { 2 }, "gamma_loss_predictions",
    "float32")
  local output = tfa.losses.gamma(graph, labels, predictions,
    { name = "gamma_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Gamma deviance")
  assert_true(tfa.losses.Gamma == tfa.losses.gamma)
end)

test("concordance_correlation is one for matching series", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "ccc_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "ccc_predictions")
  local output = tfa.metrics.concordance_correlation(graph, labels,
    predictions, { name = "ccc" })
  local value = run(graph, { [labels] = { 1, 2 },
    [predictions] = { 1, 2 } }, output)
  near(value, 1, 1e-6, "CCC")
  assert_true(tfa.metrics.ConcordanceCorrelation ==
    tfa.metrics.concordance_correlation)
end)

test("adjusted_r_square is one for a perfect fit", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "adjusted_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "adjusted_predictions")
  local output = tfa.metrics.adjusted_r_square(graph, labels, predictions,
    { input_shape = { 3 }, num_features = 1, name = "adjusted_r2" })
  local value = run(graph, { [labels] = { 1, 2, 3 },
    [predictions] = { 1, 2, 3 } }, output)
  near(value, 1, 1e-6, "adjusted R squared")
  assert_true(tfa.metrics.AdjustedRSquare == tfa.metrics.adjusted_r_square)
end)

test("smape averages symmetric percentage errors", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "smape_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "smape_predictions")
  local output = tfa.metrics.symmetric_mean_absolute_percentage_error(graph,
    labels, predictions, { name = "smape" })
  local value = run(graph, { [labels] = { 1, 2 },
    [predictions] = { 1, 4 } }, output)
  near(value, 1 / 3, 1e-6, "SMAPE")
  assert_true(tfa.metrics.SymmetricMeanAbsolutePercentageError ==
    tfa.metrics.symmetric_mean_absolute_percentage_error)
end)

test("median_absolute_percentage_error reports the median", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "mdape_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "mdape_predictions")
  local output = tfa.metrics.median_absolute_percentage_error(graph, labels,
    predictions, { input_shape = { 3 }, name = "mdape" })
  local value = run(graph, { [labels] = { 1, 2, 3 },
    [predictions] = { 1, 1, 1 } }, output)
  near(value, 0.5, 1e-6, "MdAPE")
  assert_true(tfa.metrics.MedianAbsolutePercentageError ==
    tfa.metrics.median_absolute_percentage_error)
end)

test("kendall_tau measures rank association", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 3 }, "kendall_labels")
  local predictions = tf.placeholder(graph, "float32", { 3 },
    "kendall_predictions")
  local output = tfa.metrics.kendall_tau(graph, labels, predictions,
    { input_shape = { 3 }, name = "kendall" })
  local value = run(graph, { [labels] = { 1, 2, 3 },
    [predictions] = { 1, 3, 2 } }, output)
  near(value, 1 / 3, 1e-6, "Kendall tau")
  assert_true(tfa.metrics.KendallTau == tfa.metrics.kendall_tau)
end)

test("multilabel_accuracy requires exact sample matches", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "mla_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "mla_predictions")
  local output = tfa.metrics.multilabel_accuracy(graph, labels, predictions,
    { input_shape = { 2, 2 }, name = "mla" })
  local value = run(graph, { [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 1 }, { 0, 1 } } }, output)
  near(value, 0.5, 1e-6, "multilabel accuracy")
  assert_true(tfa.metrics.MultilabelAccuracy ==
    tfa.metrics.multilabel_accuracy)
end)

test("multilabel_precision averages class precision", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "mlp_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "mlp_predictions")
  local output = tfa.metrics.multilabel_precision(graph, labels, predictions,
    { name = "mlp" })
  local value = run(graph, { [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 1 }, { 0, 1 } } }, output)
  near(value, 0.75, 1e-6, "multilabel precision")
  assert_true(tfa.metrics.MultilabelPrecision ==
    tfa.metrics.multilabel_precision)
end)

test("multilabel_recall averages class recall", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "mlr_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "mlr_predictions")
  local output = tfa.metrics.multilabel_recall(graph, labels, predictions,
    { name = "mlr" })
  local value = run(graph, { [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 1 }, { 0, 1 } } }, output)
  near(value, 1, 1e-6, "multilabel recall")
  assert_true(tfa.metrics.MultilabelRecall ==
    tfa.metrics.multilabel_recall)
end)

test("multilabel_f1 averages class F1 scores", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "mlf_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "mlf_predictions")
  local output = tfa.metrics.multilabel_f1(graph, labels, predictions,
    { name = "mlf" })
  local value = run(graph, { [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 1 }, { 0, 1 } } }, output)
  near(value, 5 / 6, 1e-6, "multilabel F1")
  assert_true(tfa.metrics.MultilabelF1 == tfa.metrics.multilabel_f1)
end)

test("multilabel_jaccard averages class IoU", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "mlj_labels")
  local predictions = tf.placeholder(graph, "float32", { 2, 2 },
    "mlj_predictions")
  local output = tfa.metrics.multilabel_jaccard(graph, labels, predictions,
    { name = "mlj" })
  local value = run(graph, { [labels] = { { 1, 0 }, { 0, 1 } },
    [predictions] = { { 1, 1 }, { 0, 1 } } }, output)
  near(value, 0.75, 1e-6, "multilabel Jaccard")
  assert_true(tfa.metrics.MultilabelJaccard ==
    tfa.metrics.multilabel_jaccard)
end)

test("charbonnier loss is smooth near zero", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } },
    "charbonnier_labels", "float32")
  local predictions = tf.constant(graph,
    { { { { 1 }, { 1 } }, { { 1 }, { 1 } } } }, "charbonnier_predictions",
    "float32")
  local output = tfa.losses.charbonnier(graph, labels, predictions,
    { epsilon = 1e-3, name = "charbonnier" })
  local value = run(graph, {}, output)
  near(value, 1e-3, 1e-6, "Charbonnier")
  assert_true(tfa.losses.Charbonnier == tfa.losses.charbonnier)
end)

test("ssim loss is zero for identical images", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "ssim_loss_labels", "float32")
  local predictions = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "ssim_loss_predictions",
    "float32")
  local output = tfa.losses.ssim(graph, labels, predictions,
    { max_value = 4, name = "ssim_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "SSIM loss")
  assert_true(tfa.losses.SSIM == tfa.losses.ssim)
end)

test("psnr loss is negative peak ratio", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "psnr_loss_labels", "float32")
  local predictions = tf.constant(graph, { 0.5, 0.5 },
    "psnr_loss_predictions", "float32")
  local output = tfa.losses.psnr(graph, labels, predictions,
    { max_value = 1, name = "psnr_loss" })
  local value = run(graph, {}, output)
  near(value, -20 * math.log(2) / math.log(10), 1e-6, "PSNR loss")
  assert_true(tfa.losses.PSNR == tfa.losses.psnr)
end)

test("total_variation loss penalizes neighbor differences", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "tv_predictions", "float32")
  local output = tfa.losses.total_variation(graph, predictions,
    { input_shape = { 1, 2, 2, 1 }, name = "total_variation" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "total variation")
  assert_true(tfa.losses.TotalVariation == tfa.losses.total_variation)
end)

test("gradient_difference loss is zero for equal gradients", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "gradient_labels", "float32")
  local predictions = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "gradient_predictions",
    "float32")
  local output = tfa.losses.gradient_difference(graph, labels, predictions,
    { input_shape = { 1, 2, 2, 1 }, name = "gradient_difference" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "gradient difference")
  assert_true(tfa.losses.GradientDifference ==
    tfa.losses.gradient_difference)
end)

test("scaled_dot_product_attention returns weights", function()
  local graph = tf.Graph.new()
  local query = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "scaled_query", "float32")
  local key = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "scaled_key", "float32")
  local value = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "scaled_value", "float32")
  local result = tfa.layers.scaled_dot_product_attention(graph, query, key,
    value, { input_shape = { 1, 2, 2 }, name = "scaled_attention" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.output, result.weights })
  assert_eq(table.concat(values[1]:shape(), ","), "1,2,2")
  assert_eq(table.concat(values[2]:shape(), ","), "1,2,3")
  near(0, 0, 0, "scaled attention")
  assert_true(tfa.layers.ScaledDotProductAttention ==
    tfa.layers.scaled_dot_product_attention)
  session:close()
end)

test("dot_product_attention preserves output shape", function()
  local graph = tf.Graph.new()
  local query = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "dot_query", "float32")
  local key = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "dot_key", "float32")
  local value = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "dot_value", "float32")
  local result = tfa.layers.dot_product_attention(graph, query, key, value,
    { input_shape = { 1, 2, 2 }, name = "dot_attention" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2")
  assert_true(tfa.layers.DotProductAttention ==
    tfa.layers.dot_product_attention)
  session:close()
end)

test("additive_attention returns output shape", function()
  local graph = tf.Graph.new()
  local query = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "additive_query", "float32")
  local key = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "additive_key", "float32")
  local value = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "additive_value", "float32")
  local result = tfa.layers.additive_attention(graph, query, key, value,
    { input_shape = { 1, 2, 2 }, name = "additive_attention" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2")
  assert_true(tfa.layers.AdditiveAttention ==
    tfa.layers.additive_attention)
  session:close()
end)

test("attention dispatches by type", function()
  local graph = tf.Graph.new()
  local query = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "dispatch_query", "float32")
  local key = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "dispatch_key", "float32")
  local value = tf.constant(graph, { { { 1, 0 }, { 0, 1 }, { 1, 1 } } },
    "dispatch_value", "float32")
  local result = tfa.layers.attention(graph, query, key, value,
    { type = "additive", input_shape = { 1, 2, 2 }, name = "dispatch" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,2,2")
  assert_true(tfa.layers.Attention == tfa.layers.attention)
  session:close()
end)

test("causal_mask blocks future positions", function()
  local graph = tf.Graph.new()
  local output = tfa.layers.causal_mask(graph, 3, { name = "causal" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,3")
  local data = values:totable()
  near(data[1][1][1], 0, 1e-6, "causal first")
  near(data[1][2][2], 0, 1e-6, "causal diagonal")
  assert_true(data[1][1][3] < -1e8)
  assert_true(tfa.layers.CausalMask == tfa.layers.causal_mask)
  session:close()
end)

test("laplacian filter detects flat regions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { { { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 } } } }, "laplacian_input", "float32")
  local output = tfa.image.laplacian(graph, input,
    { input_shape = { 1, 3, 3, 1 }, name = "laplacian" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "laplacian")
  assert_true(tfa.image.Laplacian == tfa.image.laplacian)
end)

test("prewitt filter returns zero gradient on flats", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { { { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 } } } }, "prewitt_input", "float32")
  local output = tfa.image.prewitt(graph, input,
    { input_shape = { 1, 3, 3, 1 }, name = "prewitt" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "prewitt")
  assert_true(tfa.image.Prewitt == tfa.image.prewitt)
end)

test("scharr filter returns zero gradient on flats", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { { { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 } } } }, "scharr_input", "float32")
  local output = tfa.image.scharr(graph, input,
    { input_shape = { 1, 3, 3, 1 }, name = "scharr" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "scharr")
  assert_true(tfa.image.Scharr == tfa.image.scharr)
end)

test("high_pass filter removes low frequencies", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { { { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 } } } }, "high_pass_input", "float32")
  local output = tfa.image.high_pass(graph, input,
    { input_shape = { 1, 3, 3, 1 }, name = "high_pass" })
  local values = run(graph, {}, output)
  near(values[1][2][2][1], 0, 1e-6, "high pass center")
  assert_true(tfa.image.HighPass == tfa.image.high_pass)
end)

test("unsharp_mask preserves flat image centers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { { { 1 }, { 1 }, { 1 } }, { { 1 }, { 1 }, { 1 } },
      { { 1 }, { 1 }, { 1 } } } }, "unsharp_input", "float32")
  local output = tfa.image.unsharp_mask(graph, input,
    { input_shape = { 1, 3, 3, 1 }, amount = 1, name = "unsharp" })
  local values = run(graph, {}, output)
  near(values[1][2][2][1], 1, 1e-6, "unsharp center")
  assert_true(tfa.image.UnsharpMask == tfa.image.unsharp_mask)
end)

test("sinusoidal_positional_encoding builds sin/cos values", function()
  local graph = tf.Graph.new()
  local output = tfa.layers.sinusoidal_positional_encoding(graph, 4, 4,
    { name = "sinusoidal" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  near(values[1][1][1], 0, 1e-6, "sinusoidal sin zero")
  near(values[1][1][2], 1, 1e-6, "sinusoidal cos zero")
  assert_true(tfa.layers.SinusoidalPositionalEncoding ==
    tfa.layers.sinusoidal_positional_encoding)
end)

test("learned_positional_embedding exposes trainable weights", function()
  local graph = tf.Graph.new()
  local layer = tfa.layers.learned_positional_embedding(graph, 4, 4,
    { name = "learned_positional" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,4,4")
  assert_eq(#layer.variables, 1)
  assert_true(tfa.layers.LearnedPositionalEmbedding ==
    tfa.layers.learned_positional_embedding)
  session:close()
end)

test("padding_mask marks valid positions", function()
  local graph = tf.Graph.new()
  local output = tfa.layers.padding_mask(graph, { 2, 1 },
    { maxlen = 3, name = "padding_mask" })
  local values = run(graph, {}, output)
  assert_true(values[1][1][1])
  assert_true(values[1][1][2])
  assert_true(not values[2][1][2])
  assert_true(tfa.layers.PaddingMask == tfa.layers.padding_mask)
end)

test("positional_encoding dispatches to learned embeddings", function()
  local graph = tf.Graph.new()
  local layer = tfa.layers.positional_encoding(graph, 4, 4,
    { trainable = true, name = "positional" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,4,4")
  assert_true(tfa.layers.PositionalEncoding ==
    tfa.layers.positional_encoding)
  session:close()
end)

test("relative_position_bias exposes per-head biases", function()
  local graph = tf.Graph.new()
  local layer = tfa.layers.relative_position_bias(graph, 3, 2,
    { name = "relative_bias" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.bias })[1]
  assert_eq(table.concat(values:shape(), ","), "2,3,3")
  assert_true(tfa.layers.RelativePositionBias ==
    tfa.layers.relative_position_bias)
  session:close()
end)

test("feed_forward projects rank-3 inputs", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } }, { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "feed_forward_input", "float32")
  local layer = tfa.layers.feed_forward(graph, input, 8,
    { input_shape = { 2, 3, 4 }, activation = "relu", name = "feed_forward" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "2,3,4")
  assert_eq(#layer.variables, 4)
  assert_true(tfa.layers.FeedForward == tfa.layers.feed_forward)
  session:close()
end)

test("position_wise_feed_forward aliases feed_forward", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0 }, { 0, 1 } } },
    "position_wise_input", "float32")
  local layer = tfa.layers.position_wise_feed_forward(graph, input, 4,
    { input_shape = { 1, 2, 2 }, name = "position_wise" })
  assert_eq(#layer.variables, 4)
  assert_true(tfa.layers.PositionWiseFeedForward ==
    tfa.layers.position_wise_feed_forward)
end)

test("transformer_encoder_block preserves shape", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "encoder_block_input", "float32")
  local layer = tfa.layers.transformer_encoder_block(graph, input,
    { input_shape = { 1, 3, 4 }, num_heads = 2, name = "encoder_block" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(#layer.initializers > 0)
  assert_true(tfa.layers.TransformerEncoderBlock ==
    tfa.layers.transformer_encoder_block)
  session:close()
end)

test("transformer_encoder stacks blocks", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "encoder_input", "float32")
  local layer = tfa.layers.transformer_encoder(graph, input,
    { input_shape = { 1, 3, 4 }, num_heads = 2, layers = 2,
      name = "encoder" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(tfa.layers.TransformerEncoder == tfa.layers.transformer_encoder)
  session:close()
end)

test("token_position_embedding combines tokens and positions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 } }, "token_ids", "int32")
  local layer = tfa.layers.token_position_embedding(graph, input, 10, 4,
    { input_shape = { 1, 3 }, name = "token_position" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(#layer.variables >= 1)
  assert_true(tfa.layers.TokenPositionEmbedding ==
    tfa.layers.token_position_embedding)
  session:close()
end)

test("masked_multi_head_attention applies a causal mask", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "masked_attention_input", "float32")
  local layer = tfa.layers.masked_multi_head_attention(graph, input,
    { input_shape = { 1, 3, 4 }, num_heads = 2, name = "masked_attention" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.attention })
  assert_eq(table.concat(values[1]:shape(), ","), "1,3,4")
  assert_eq(table.concat(values[2]:shape(), ","), "1,2,3,3")
  near(values[2]:totable()[1][1][1][3], 0, 1e-6, "masked future weight")
  assert_true(tfa.layers.MaskedMultiHeadAttention ==
    tfa.layers.masked_multi_head_attention)
  session:close()
end)

test("cross_attention attends to encoder key/values", function()
  local graph = tf.Graph.new()
  local query = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "cross_query", "float32")
  local key_value = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 }, { 1, 1, 1, 0 } } }, "cross_key_value", "float32")
  local layer = tfa.layers.cross_attention(graph, query, key_value,
    { query_shape = { 1, 3, 4 }, key_shape = { 1, 4, 4 }, num_heads = 2,
      name = "cross_attention" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(tfa.layers.CrossAttention == tfa.layers.cross_attention)
  session:close()
end)

test("transformer_decoder_block preserves decoder shape", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "decoder_block_input", "float32")
  local encoder = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 }, { 1, 1, 1, 0 } } }, "decoder_block_encoder", "float32")
  local layer = tfa.layers.transformer_decoder_block(graph, input, encoder,
    { input_shape = { 1, 3, 4 }, encoder_shape = { 1, 4, 4 }, num_heads = 2,
      name = "decoder_block" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(#layer.initializers > 0)
  assert_true(tfa.layers.TransformerDecoderBlock ==
    tfa.layers.transformer_decoder_block)
  session:close()
end)

test("transformer_decoder stacks decoder blocks", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "decoder_input", "float32")
  local encoder = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 }, { 1, 1, 1, 0 } } }, "decoder_encoder", "float32")
  local layer = tfa.layers.transformer_decoder(graph, input, encoder,
    { input_shape = { 1, 3, 4 }, encoder_shape = { 1, 4, 4 }, num_heads = 2,
      layers = 2, name = "decoder" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(tfa.layers.TransformerDecoder == tfa.layers.transformer_decoder)
  session:close()
end)

test("transformer combines encoder and decoder", function()
  local graph = tf.Graph.new()
  local encoder_input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 }, { 1, 1, 1, 0 } } }, "transformer_encoder_input",
    "float32")
  local decoder_input = tf.constant(graph, { { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
    { 0, 0, 1, 0 } } }, "transformer_decoder_input", "float32")
  local layer = tfa.layers.transformer(graph, encoder_input, decoder_input,
    { encoder_input_shape = { 1, 4, 4 }, decoder_input_shape = { 1, 3, 4 },
      num_heads = 2, encoder_layers = 1, decoder_layers = 1,
      name = "transformer" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,3,4")
  assert_true(tfa.layers.Transformer == tfa.layers.transformer)
  session:close()
end)

test("rgb_to_hsl converts primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } }, "hsl_red",
    "float32")
  local output = tfa.image.rgb_to_hsl(graph, input, { name = "rgb_hsl" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0, 1e-6, "HSL hue")
  near(values[1][1][1][2], 1, 1e-6, "HSL saturation")
  near(values[1][1][1][3], 0.5, 1e-6, "HSL lightness")
  assert_true(tfa.image.RGBToHSL == tfa.image.rgb_to_hsl)
end)

test("hsl_to_rgb restores primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0, 1, 0.5 } } } }, "hsl_input",
    "float32")
  local output = tfa.image.hsl_to_rgb(graph, input, { name = "hsl_rgb" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-5, "HSL red")
  near(values[1][1][1][2], 0, 1e-5, "HSL green")
  near(values[1][1][1][3], 0, 1e-5, "HSL blue")
  assert_true(tfa.image.HSLToRGB == tfa.image.hsl_to_rgb)
end)

test("rgb_to_lab converts white to neutral lightness", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 1, 1 } } } }, "lab_white",
    "float32")
  local output = tfa.image.rgb_to_lab(graph, input, { name = "rgb_lab" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 100, 1e-3, "LAB lightness")
  near(values[1][1][1][2], 0, 1e-3, "LAB a")
  near(values[1][1][1][3], 0, 1e-3, "LAB b")
  assert_true(tfa.image.RGBToLAB == tfa.image.rgb_to_lab)
end)

test("lab_to_rgb round-trips primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } }, "lab_red",
    "float32")
  local lab = tfa.image.rgb_to_lab(graph, input, { name = "roundtrip_lab" })
  local output = tfa.image.lab_to_rgb(graph, lab, { name = "roundtrip_rgb" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-4, "roundtrip red")
  near(values[1][1][1][2], 0, 1e-4, "roundtrip green")
  near(values[1][1][1][3], 0, 1e-4, "roundtrip blue")
  assert_true(tfa.image.LABToRGB == tfa.image.lab_to_rgb)
end)

test("luminance weights RGB channels", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } }, "luminance_red",
    "float32")
  local output = tfa.image.luminance(graph, input, { name = "luminance" })
  local values = run(graph, {}, output)
  near(values[1][1], 0.2126, 1e-6, "luminance")
  assert_true(tfa.image.Luminance == tfa.image.luminance)
end)

test("rnn_cell produces a hidden state", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 } }, "rnn_cell_input",
    "float32")
  local layer = tfa.layers.rnn_cell(graph, input, nil, 4,
    { input_shape = { 1, 3 }, name = "rnn_cell" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,4")
  assert_eq(#layer.variables, 3)
  assert_true(tfa.layers.RNNCell == tfa.layers.rnn_cell)
  session:close()
end)

test("lstm_cell returns hidden and cell states", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 } }, "lstm_cell_input",
    "float32")
  local layer = tfa.layers.lstm_cell(graph, input, nil, nil, 4,
    { input_shape = { 1, 3 }, name = "lstm_cell" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.state_h, layer.state_c })
  assert_eq(table.concat(values[1]:shape(), ","), "1,4")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4")
  assert_eq(#layer.variables, 3)
  assert_true(tfa.layers.LSTMCell == tfa.layers.lstm_cell)
  session:close()
end)

test("gru_cell returns a hidden state", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 } }, "gru_cell_input",
    "float32")
  local layer = tfa.layers.gru_cell(graph, input, nil, 4,
    { input_shape = { 1, 3 }, name = "gru_cell" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,4")
  assert_eq(#layer.variables, 3)
  assert_true(tfa.layers.GRUCell == tfa.layers.gru_cell)
  session:close()
end)

test("simple_rnn unrolls over the time axis", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "simple_rnn_input",
    "float32")
  local layer = tfa.layers.simple_rnn(graph, input, 4,
    { input_shape = { 1, 5, 3 }, name = "simple_rnn" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.state })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,4")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4")
  assert_true(tfa.layers.SimpleRNN == tfa.layers.simple_rnn)
  session:close()
end)

test("lstm unrolls and returns final states", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "lstm_input", "float32")
  local layer = tfa.layers.lstm(graph, input, 4,
    { input_shape = { 1, 5, 3 }, name = "lstm" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.state_h,
    layer.state_c })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,4")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4")
  assert_eq(table.concat(values[3]:shape(), ","), "1,4")
  assert_true(tfa.layers.LSTM == tfa.layers.lstm)
  session:close()
end)

test("gru unrolls over the time axis", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "gru_input", "float32")
  local layer = tfa.layers.gru(graph, input, 4,
    { input_shape = { 1, 5, 3 }, name = "gru" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.state })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,4")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4")
  assert_true(tfa.layers.GRU == tfa.layers.gru)
  session:close()
end)

test("rnn dispatches to the selected cell", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "rnn_dispatch_input",
    "float32")
  local layer = tfa.layers.rnn(graph, input, 4,
    { input_shape = { 1, 5, 3 }, cell = "lstm", name = "rnn_dispatch" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })[1]
  assert_eq(table.concat(values:shape(), ","), "1,5,4")
  assert_true(tfa.layers.RNN == tfa.layers.rnn)
  session:close()
end)

test("bidirectional_simple_rnn concatenates directions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "bidirectional_input",
    "float32")
  local layer = tfa.layers.bidirectional_simple_rnn(graph, input, 4,
    { input_shape = { 1, 5, 3 }, name = "bidirectional" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,8")
  assert_true(tfa.layers.BidirectionalSimpleRNN ==
    tfa.layers.bidirectional_simple_rnn)
  session:close()
end)

test("bidirectional_lstm exposes both direction states", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "bidirectional_lstm_input",
    "float32")
  local layer = tfa.layers.bidirectional_lstm(graph, input, 4,
    { input_shape = { 1, 5, 3 }, name = "bidirectional_lstm" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output, layer.forward_state_h,
    layer.backward_state_h })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,8")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4")
  assert_eq(table.concat(values[3]:shape(), ","), "1,4")
  assert_true(tfa.layers.BidirectionalLSTM == tfa.layers.bidirectional_lstm)
  session:close()
end)

test("deep_rnn stacks recurrent layers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2, 3 }, { 1, 2, 3 },
    { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } } }, "deep_rnn_input",
    "float32")
  local layer = tfa.layers.deep_rnn(graph, input, 4,
    { input_shape = { 1, 5, 3 }, cell = "gru", layers = 2, name = "deep_rnn" })
  local session = tf.Session.new(graph)
  session:run({}, {}, layer.initializers)
  local values = session:run({}, { layer.output })
  assert_eq(table.concat(values[1]:shape(), ","), "1,5,4")
  assert_true(tfa.layers.DeepRNN == tfa.layers.deep_rnn)
  session:close()
end)

test("rgb_to_luv converts white to neutral lightness", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 1, 1 } } } }, "luv_white",
    "float32")
  local output = tfa.image.rgb_to_luv(graph, input, { name = "rgb_luv" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 100, 1e-3, "LUV lightness")
  near(values[1][1][1][2], 0, 1e-3, "LUV u")
  near(values[1][1][1][3], 0, 1e-3, "LUV v")
  assert_true(tfa.image.RGBToLUV == tfa.image.rgb_to_luv)
end)

test("luv_to_rgb round-trips primary colors", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1, 0, 0 } } } }, "luv_red",
    "float32")
  local luv = tfa.image.rgb_to_luv(graph, input, { name = "roundtrip_luv" })
  local output = tfa.image.luv_to_rgb(graph, luv, { name = "roundtrip_luv_rgb" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-4, "LUV roundtrip red")
  near(values[1][1][1][2], 0, 1e-4, "LUV roundtrip green")
  near(values[1][1][1][3], 0, 1e-4, "LUV roundtrip blue")
  assert_true(tfa.image.LUVToRGB == tfa.image.luv_to_rgb)
end)

test("xyz_to_luv converts D65 white", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.95047, 1, 1.08883 } } } },
    "xyz_white", "float32")
  local output = tfa.image.xyz_to_luv(graph, input, { name = "xyz_luv" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 100, 1e-3, "XYZ LUV lightness")
  near(values[1][1][1][2], 0, 1e-3, "XYZ LUV u")
  near(values[1][1][1][3], 0, 1e-3, "XYZ LUV v")
  assert_true(tfa.image.XYZToLUV == tfa.image.xyz_to_luv)
end)

test("luv_to_xyz round-trips D65 white", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 0.95047, 1, 1.08883 } } } },
    "luv_xyz_white", "float32")
  local luv = tfa.image.xyz_to_luv(graph, input, { name = "white_luv" })
  local output = tfa.image.luv_to_xyz(graph, luv, { name = "white_xyz" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 0.95047, 1e-3, "LUV XYZ x")
  near(values[1][1][1][2], 1, 1e-3, "LUV XYZ y")
  near(values[1][1][1][3], 1.08883, 1e-3, "LUV XYZ z")
  assert_true(tfa.image.LUVToXYZ == tfa.image.luv_to_xyz)
end)

test("lab_to_luv converts neutral Lab", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 100, 0, 0 } } } }, "lab_white",
    "float32")
  local output = tfa.image.lab_to_luv(graph, input, { name = "lab_luv" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 100, 1e-3, "Lab LUV lightness")
  near(values[1][1][1][2], 0, 1e-3, "Lab LUV u")
  near(values[1][1][1][3], 0, 1e-3, "Lab LUV v")
  assert_true(tfa.image.LABToLUV == tfa.image.lab_to_luv)
end)

test("sequence_mask marks positions below lengths", function()
  local graph = tf.Graph.new()
  local lengths = tf.constant(graph, { 2, 0 }, "sequence_lengths", "int32")
  local output = tfa.layers.sequence_mask(graph, lengths, 3,
    { name = "sequence_mask" })
  local values = run(graph, {}, output)
  assert_true(values[1][1])
  assert_true(values[1][2])
  assert_true(not values[1][3])
  assert_true(not values[2][1])
  assert_true(tfa.layers.SequenceMask == tfa.layers.sequence_mask)
end)

test("masking flags zero timesteps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2 }, { 0, 0 }, { 3, 4 } } },
    "masking_input", "float32")
  local layer = tfa.layers.masking(graph, input,
    { input_shape = { 1, 3, 2 }, name = "masking" })
  local values = run(graph, {}, layer.mask)
  assert_true(values[1][1])
  assert_true(not values[1][2])
  assert_true(values[1][3])
  assert_true(tfa.layers.Masking == tfa.layers.masking)
end)

test("masked_softmax zeroes masked positions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2 }, { 0, 0 }, { 3, 4 } } },
    "masked_softmax_input", "float32")
  local mask = tf.constant(graph, { { true, false, true } }, "softmax_mask",
    "bool")
  local output = tfa.layers.masked_softmax(graph, input, mask,
    { input_shape = { 1, 3, 2 }, name = "masked_softmax" })
  local values = run(graph, {}, output)
  near(values[1][2][1], 0, 1e-6, "masked softmax masked")
  near(values[1][1][1] + values[1][3][1], 1, 1e-6, "masked softmax sum")
  assert_true(tfa.layers.MaskedSoftmax == tfa.layers.masked_softmax)
end)

test("masked_mean averages valid timesteps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2 }, { 0, 0 }, { 3, 4 } } },
    "masked_mean_input", "float32")
  local mask = tf.constant(graph, { { true, false, true } }, "mean_mask",
    "bool")
  local output = tfa.layers.masked_mean(graph, input, mask,
    { input_shape = { 1, 3, 2 }, name = "masked_mean" })
  local values = run(graph, {}, output)
  near(values[1][1], 2, 1e-6, "masked mean first")
  near(values[1][2], 3, 1e-6, "masked mean second")
  assert_true(tfa.layers.MaskedMean == tfa.layers.masked_mean)
end)

test("masked_max ignores masked timesteps", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { 1, 2 }, { 9, 9 }, { 3, 4 } } },
    "masked_max_input", "float32")
  local mask = tf.constant(graph, { { true, false, true } }, "max_mask",
    "bool")
  local output = tfa.layers.masked_max(graph, input, mask,
    { input_shape = { 1, 3, 2 }, name = "masked_max" })
  local values = run(graph, {}, output)
  near(values[1][1], 3, 1e-6, "masked max first")
  near(values[1][2], 4, 1e-6, "masked max second")
  assert_true(tfa.layers.MaskedMax == tfa.layers.masked_max)
end)

test("image mae measures absolute error", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "mae_first", "float32")
  local second = tf.constant(graph, { 0.5, 0.5 }, "mae_second", "float32")
  local output = tfa.image.mae(graph, first, second, { name = "image_mae" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "image MAE")
  assert_true(tfa.image.MAE == tfa.image.mae)
end)

test("image rmse measures root error", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 0, 1 }, "rmse_first", "float32")
  local second = tf.constant(graph, { 0.5, 0.5 }, "rmse_second", "float32")
  local output = tfa.image.rmse(graph, first, second, { name = "image_rmse" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "image RMSE")
  assert_true(tfa.image.RMSE == tfa.image.rmse)
end)

test("image sam is zero for identical spectra", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { { { 1, 0 } } } }, "sam_first",
    "float32")
  local second = tf.constant(graph, { { { { 1, 0 } } } }, "sam_second",
    "float32")
  local output = tfa.image.sam(graph, first, second,
    { input_shape = { 1, 1, 1, 2 }, name = "image_sam" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "image SAM")
  assert_true(tfa.image.SAM == tfa.image.sam)
end)

test("image ergas is zero for identical images", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { { { 1, 2 } } } }, "ergas_first",
    "float32")
  local second = tf.constant(graph, { { { { 1, 2 } } } }, "ergas_second",
    "float32")
  local output = tfa.image.ergas(graph, first, second,
    { input_shape = { 1, 1, 1, 2 }, name = "image_ergas" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "image ERGAS")
  assert_true(tfa.image.ERGAS == tfa.image.ergas)
end)

test("image scc is one for identical images", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "scc_first", "float32")
  local second = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "scc_second", "float32")
  local output = tfa.image.scc(graph, first, second, { name = "image_scc" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "image SCC")
  assert_true(tfa.image.SCC == tfa.image.scc)
end)

test("precision_at_k measures top-k precision", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "pak_labels")
  local scores = tf.placeholder(graph, "float32", { 2, 4 }, "pak_scores")
  local output = tfa.metrics.precision_at_k(graph, labels, scores, 2,
    { input_shape = { 2, 4 }, name = "pak" })
  local value = run(graph, { [labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 0 } },
    [scores] = { { 0.9, 0.8, 0.7, 0.6 }, { 0.4, 0.9, 0.8, 0.7 } } }, output)
  near(value, 0.5, 1e-6, "precision at k")
  assert_true(tfa.metrics.PrecisionAtK == tfa.metrics.precision_at_k)
end)

test("recall_at_k measures top-k recall", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "rak_labels")
  local scores = tf.placeholder(graph, "float32", { 2, 4 }, "rak_scores")
  local output = tfa.metrics.recall_at_k(graph, labels, scores, 2,
    { input_shape = { 2, 4 }, name = "rak" })
  local value = run(graph, { [labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 0 } },
    [scores] = { { 0.9, 0.8, 0.7, 0.6 }, { 0.4, 0.9, 0.8, 0.7 } } }, output)
  near(value, 0.75, 1e-6, "recall at k")
  assert_true(tfa.metrics.RecallAtK == tfa.metrics.recall_at_k)
end)

test("hit_rate_at_k measures any relevant hit", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "hrk_labels")
  local scores = tf.placeholder(graph, "float32", { 2, 4 }, "hrk_scores")
  local output = tfa.metrics.hit_rate_at_k(graph, labels, scores, 2,
    { input_shape = { 2, 4 }, name = "hrk" })
  local value = run(graph, { [labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 0 } },
    [scores] = { { 0.9, 0.8, 0.7, 0.6 }, { 0.4, 0.9, 0.8, 0.7 } } }, output)
  near(value, 1, 1e-6, "hit rate at k")
  assert_true(tfa.metrics.HitRateAtK == tfa.metrics.hit_rate_at_k)
end)

test("average_precision accumulates top-k hits", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "ap_labels")
  local scores = tf.placeholder(graph, "float32", { 2, 4 }, "ap_scores")
  local output = tfa.metrics.average_precision(graph, labels, scores, 2,
    { input_shape = { 2, 4 }, name = "ap" })
  local value = run(graph, { [labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 0 } },
    [scores] = { { 0.9, 0.8, 0.7, 0.6 }, { 0.4, 0.9, 0.8, 0.7 } } }, output)
  near(value, 0.75, 1e-6, "average precision")
  assert_true(tfa.metrics.AveragePrecision == tfa.metrics.average_precision)
end)

test("mean_reciprocal_rank scores first hits", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2, 4 }, "mrr_labels")
  local scores = tf.placeholder(graph, "float32", { 2, 4 }, "mrr_scores")
  local output = tfa.metrics.mean_reciprocal_rank(graph, labels, scores, 2,
    { input_shape = { 2, 4 }, name = "mrr" })
  local value = run(graph, { [labels] = { { 1, 0, 1, 0 }, { 0, 1, 0, 0 } },
    [scores] = { { 0.9, 0.8, 0.7, 0.6 }, { 0.4, 0.9, 0.8, 0.7 } } }, output)
  near(value, 1, 1e-6, "mean reciprocal rank")
  assert_true(tfa.metrics.MeanReciprocalRank ==
    tfa.metrics.mean_reciprocal_rank)
end)

test("brier_score measures probability error", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "brier_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "brier_predictions")
  local output = tfa.metrics.brier_score(graph, labels, predictions,
    { name = "brier" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, 0.01, 1e-6, "Brier score")
  assert_true(tfa.metrics.BrierScore == tfa.metrics.brier_score)
end)

test("negative_log_likelihood scores probabilities", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "nll_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "nll_predictions")
  local output = tfa.metrics.negative_log_likelihood(graph, labels,
    predictions, { name = "nll" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, -math.log(0.9), 1e-6, "NLL")
  assert_true(tfa.metrics.NegativeLogLikelihood ==
    tfa.metrics.negative_log_likelihood)
end)

test("expected_calibration_error averages bin gaps", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "ece_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "ece_predictions")
  local output = tfa.metrics.expected_calibration_error(graph, labels,
    predictions, { bins = 10, name = "ece" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, 0.1, 1e-6, "ECE")
  assert_true(tfa.metrics.ExpectedCalibrationError ==
    tfa.metrics.expected_calibration_error)
end)

test("maximum_calibration_error reports the worst bin", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "mce_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "mce_predictions")
  local output = tfa.metrics.maximum_calibration_error(graph, labels,
    predictions, { bins = 10, name = "mce" })
  local value = run(graph, { [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, output)
  near(value, 0.1, 1e-6, "MCE")
  assert_true(tfa.metrics.MaximumCalibrationError ==
    tfa.metrics.maximum_calibration_error)
end)

test("calibration_curve returns per-bin statistics", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 2 }, "curve_labels")
  local predictions = tf.placeholder(graph, "float32", { 2 },
    "curve_predictions")
  local curve = tfa.metrics.calibration_curve(graph, labels, predictions,
    { bins = 10, name = "curve" })
  local session = tf.Session.new(graph)
  local values = session:run({ [labels] = { 1, 0 },
    [predictions] = { 0.9, 0.1 } }, { curve.confidence, curve.accuracy,
    curve.counts })
  assert_eq(table.concat(values[1]:shape(), ","), "10")
  near(values[3]:totable()[2], 1, 0, "calibration bin count")
  near(values[3]:totable()[10], 1, 0, "calibration last count")
  assert_true(tfa.metrics.CalibrationCurve == tfa.metrics.calibration_curve)
  session:close()
end)

test("iou loss is zero for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 1, 1 } }, "iou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 1, 1 } },
    "iou_predictions", "float32")
  local output = tfa.losses.iou(graph, labels, predictions, { name = "iou" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "IoU loss")
  assert_true(tfa.losses.IOU == tfa.losses.iou)
end)

test("alpha_iou loss is zero for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 1, 1 } }, "alpha_iou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 1, 1 } },
    "alpha_iou_predictions", "float32")
  local output = tfa.losses.alpha_iou(graph, labels, predictions,
    { alpha = 2, name = "alpha_iou" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Alpha IoU loss")
  assert_true(tfa.losses.AlphaIOU == tfa.losses.alpha_iou)
end)

test("diou loss penalizes center distance", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 1, 1 } }, "diou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 2, 2, 3, 3 } },
    "diou_predictions", "float32")
  local output = tfa.losses.diou(graph, labels, predictions, { name = "diou" })
  local value = run(graph, {}, output)
  near(value, 1.4444444, 1e-5, "DIoU loss")
  assert_true(tfa.losses.DIOU == tfa.losses.diou)
end)

test("ciou loss penalizes aspect ratio", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 1 } }, "ciou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 2, 2, 3, 4 } },
    "ciou_predictions", "float32")
  local output = tfa.losses.ciou(graph, labels, predictions, { name = "ciou" })
  local value = run(graph, {}, output)
  assert_true(value > 1, "CIoU should exceed one for disjoint boxes")
  assert_true(tfa.losses.CIOU == tfa.losses.ciou)
end)

test("eiou loss penalizes box dimensions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 1, 1 } }, "eiou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 2, 2, 3, 3 } },
    "eiou_predictions", "float32")
  local output = tfa.losses.eiou(graph, labels, predictions, { name = "eiou" })
  local value = run(graph, {}, output)
  near(value, 1.4444444, 1e-5, "EIoU loss")
  assert_true(tfa.losses.EIOU == tfa.losses.eiou)
end)

test("pixel_accuracy measures correct class ids", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "pixel_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "pixel_predictions", "int32")
  local output = tfa.metrics.pixel_accuracy(graph, labels, predictions,
    { num_classes = 2, name = "pixel_accuracy" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "pixel accuracy")
  assert_true(tfa.metrics.PixelAccuracy == tfa.metrics.pixel_accuracy)
end)

test("mean_pixel_accuracy averages class recalls", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "mpa_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "mpa_predictions", "int32")
  local output = tfa.metrics.mean_pixel_accuracy(graph, labels, predictions,
    { num_classes = 2, name = "mean_pixel_accuracy" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "mean pixel accuracy")
  assert_true(tfa.metrics.MeanPixelAccuracy ==
    tfa.metrics.mean_pixel_accuracy)
end)

test("mean_dice averages class dice scores", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "dice_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "dice_predictions", "int32")
  local output = tfa.metrics.mean_dice(graph, labels, predictions,
    { num_classes = 2, name = "mean_dice" })
  local value = run(graph, {}, output)
  near(value, 11 / 15, 1e-6, "mean dice")
  assert_true(tfa.metrics.MeanDice == tfa.metrics.mean_dice)
end)

test("frequency_weighted_iou weights classes by frequency", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "fwiou_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "fwiou_predictions", "int32")
  local output = tfa.metrics.frequency_weighted_iou(graph, labels, predictions,
    { num_classes = 2, name = "fwiou" })
  local value = run(graph, {}, output)
  near(value, 7 / 12, 1e-6, "frequency weighted IoU")
  assert_true(tfa.metrics.FrequencyWeightedIOU ==
    tfa.metrics.frequency_weighted_iou)
end)

test("mean_specificity averages class specificities", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "specificity_labels",
    "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "specificity_predictions", "int32")
  local output = tfa.metrics.mean_specificity(graph, labels, predictions,
    { num_classes = 2, name = "mean_specificity" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "mean specificity")
  assert_true(tfa.metrics.MeanSpecificity == tfa.metrics.mean_specificity)
end)

test("jaccard loss is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "jaccard_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 0, 1, 0 },
    "jaccard_predictions", "float32")
  local output = tfa.losses.jaccard(graph, labels, predictions,
    { name = "jaccard" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Jaccard loss")
  assert_true(tfa.losses.Jaccard == tfa.losses.jaccard)
end)

test("focal_tversky is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "tversky_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 0, 1, 0 },
    "tversky_predictions", "float32")
  local output = tfa.losses.focal_tversky(graph, labels, predictions,
    { name = "focal_tversky" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Focal Tversky loss")
  assert_true(tfa.losses.FocalTversky == tfa.losses.focal_tversky)
end)

test("sensitivity loss is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "sensitivity_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 0, 1, 0 },
    "sensitivity_predictions", "float32")
  local output = tfa.losses.sensitivity(graph, labels, predictions,
    { name = "sensitivity" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Sensitivity loss")
  assert_true(tfa.losses.Sensitivity == tfa.losses.sensitivity)
end)

test("specificity loss is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "specificity_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 0, 1, 0 },
    "specificity_predictions", "float32")
  local output = tfa.losses.specificity(graph, labels, predictions,
    { name = "specificity" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Specificity loss")
  assert_true(tfa.losses.Specificity == tfa.losses.specificity)
end)

test("balanced_crossentropy is near zero for confident masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "balanced_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 0, 1, 0 },
    "balanced_predictions", "float32")
  local output = tfa.losses.balanced_crossentropy(graph, labels, predictions,
    { weights = { 1, 2 }, name = "balanced" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Balanced crossentropy")
  assert_true(tfa.losses.BalancedCrossentropy ==
    tfa.losses.balanced_crossentropy)
end)

test("token_accuracy measures argmax correctness", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "token_labels", "int32")
  local logits = tf.constant(graph, { { 0.9, 0.1, 0 }, { 0.1, 0.8, 0.1 },
    { 0.1, 0.7, 0.2 } }, "token_logits", "float32")
  local output = tfa.metrics.token_accuracy(graph, labels, logits,
    { input_shape = { 3, 3 }, name = "token_accuracy" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "token accuracy")
  assert_true(tfa.metrics.TokenAccuracy == tfa.metrics.token_accuracy)
end)

test("sequence_accuracy requires all tokens correct", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 1, 2 } }, "sequence_labels",
    "int32")
  local logits = tf.constant(graph, { { { 0.9, 0.1, 0 }, { 0.1, 0.8, 0.1 },
    { 0.1, 0.7, 0.2 } } }, "sequence_logits", "float32")
  local output = tfa.metrics.sequence_accuracy(graph, labels, logits,
    { input_shape = { 1, 3, 3 }, name = "sequence_accuracy" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "sequence accuracy")
  assert_true(tfa.metrics.SequenceAccuracy ==
    tfa.metrics.sequence_accuracy)
end)

test("masked_token_accuracy ignores masked tokens", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "masked_labels", "int32")
  local logits = tf.constant(graph, { { 0.9, 0.1, 0 }, { 0.1, 0.8, 0.1 },
    { 0.1, 0.7, 0.2 } }, "masked_logits", "float32")
  local mask = tf.constant(graph, { true, false, true }, "token_mask", "bool")
  local output = tfa.metrics.masked_token_accuracy(graph, labels, logits, mask,
    { input_shape = { 3, 3 }, name = "masked_accuracy" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "masked token accuracy")
  assert_true(tfa.metrics.MaskedTokenAccuracy ==
    tfa.metrics.masked_token_accuracy)
end)

test("balanced_token_accuracy averages class recalls", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "balanced_token_labels",
    "int32")
  local logits = tf.constant(graph, { { 0.9, 0.1, 0 }, { 0.1, 0.8, 0.1 },
    { 0.1, 0.7, 0.2 } }, "balanced_token_logits", "float32")
  local output = tfa.metrics.balanced_token_accuracy(graph, labels, logits,
    { input_shape = { 3, 3 }, num_classes = 3, name = "balanced_token" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "balanced token accuracy")
  assert_true(tfa.metrics.BalancedTokenAccuracy ==
    tfa.metrics.balanced_token_accuracy)
end)

test("top_k_token_accuracy accepts hits in top k", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "top_k_labels", "int32")
  local logits = tf.constant(graph, { { 0.9, 0.1, 0 }, { 0.1, 0.8, 0.1 },
    { 0.1, 0.7, 0.2 } }, "top_k_logits", "float32")
  local output = tfa.metrics.top_k_token_accuracy(graph, labels, logits, 2,
    { input_shape = { 3, 3 }, name = "top_k_token" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "top-k token accuracy")
  assert_true(tfa.metrics.TopKTokenAccuracy ==
    tfa.metrics.top_k_token_accuracy)
end)

test("cross_entropy measures sparse log loss", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "ce_labels", "int32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "ce_logits",
    "float32")
  local output = tfa.metrics.cross_entropy(graph, labels, logits,
    { input_shape = { 2, 2 }, name = "cross_entropy" })
  local value = run(graph, {}, output)
  near(value, 0.126928, 1e-6, "cross entropy")
  assert_true(tfa.metrics.CrossEntropy == tfa.metrics.cross_entropy)
end)

test("perplexity exponentiates cross entropy", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "ppl_labels", "int32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "ppl_logits",
    "float32")
  local output = tfa.metrics.perplexity(graph, labels, logits,
    { input_shape = { 2, 2 }, name = "perplexity" })
  local value = run(graph, {}, output)
  near(value, 1.135335, 1e-6, "perplexity")
  assert_true(tfa.metrics.Perplexity == tfa.metrics.perplexity)
end)

test("bits_per_token converts nats to bits", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "bits_labels", "int32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "bits_logits",
    "float32")
  local output = tfa.metrics.bits_per_token(graph, labels, logits,
    { input_shape = { 2, 2 }, name = "bits_per_token" })
  local value = run(graph, {}, output)
  near(value, 0.183118, 1e-6, "bits per token")
  assert_true(tfa.metrics.BitsPerToken == tfa.metrics.bits_per_token)
end)

test("label_smoothed_crossentropy smooths targets", function()
  local graph = tf.Graph.new()
  local one_hot = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "smooth_labels",
    "float32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "smooth_logits",
    "float32")
  local output = tfa.losses.label_smoothed_crossentropy(graph, one_hot, logits,
    { input_shape = { 2, 2 }, smoothing = 0.1, name = "smooth_loss" })
  local value = run(graph, {}, output)
  near(value, 0.226928, 1e-6, "label smoothing")
  assert_true(tfa.losses.LabelSmoothedCrossentropy ==
    tfa.losses.label_smoothed_crossentropy)
end)

test("sparse_label_smoothed_crossentropy accepts ids", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "sparse_smooth_labels", "int32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } },
    "sparse_smooth_logits", "float32")
  local output = tfa.losses.sparse_label_smoothed_crossentropy(graph, labels,
    logits, { input_shape = { 2, 2 }, smoothing = 0.1,
      name = "sparse_smooth_loss" })
  local value = run(graph, {}, output)
  near(value, 0.226928, 1e-6, "sparse label smoothing")
  assert_true(tfa.losses.SparseLabelSmoothedCrossentropy ==
    tfa.losses.sparse_label_smoothed_crossentropy)
end)

test("zoom keeps image size for in and out factors", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } }, "zoom_input", "float32")
  local zoomed_in = tfa.image.zoom(graph, input, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "zoom_in" })
  local zoomed_out = tfa.image.zoom(graph, input, 0.5,
    { input_shape = { 1, 4, 4, 1 }, name = "zoom_out" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { zoomed_in, zoomed_out })
  assert_eq(table.concat(values[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(values[2]:shape(), ","), "1,4,4,1")
  assert_true(tfa.image.Zoom == tfa.image.zoom)
  session:close()
end)

test("zoom_to_fit pads to target size", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } }, { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } } } }, "zoom_fit_input", "float32")
  local output = tfa.image.zoom_to_fit(graph, input, 3, 3,
    { input_shape = { 1, 4, 4, 1 }, name = "zoom_fit" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 3)
  assert_eq(#values[1][1], 3)
  assert_true(tfa.image.ZoomToFit == tfa.image.zoom_to_fit)
end)

test("pad_to_square pads rectangular images", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
  } }, "square_input", "float32")
  local output = tfa.image.pad_to_square(graph, input,
    { input_shape = { 1, 2, 4, 1 }, name = "pad_square" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  assert_eq(#values[1][1], 4)
  assert_true(tfa.image.PadToSquare == tfa.image.pad_to_square)
end)

test("center_crop_to_size extracts the center", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } }, "center_crop_input", "float32")
  local output = tfa.image.center_crop_to_size(graph, input, 2, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "center_crop_size" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 6, 1e-6, "center crop first")
  near(values[1][2][2][1], 11, 1e-6, "center crop last")
  assert_true(tfa.image.CenterCropToSize == tfa.image.center_crop_to_size)
end)

test("crop_to_size extracts from an offset", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } }, "crop_size_input", "float32")
  local output = tfa.image.crop_to_size(graph, input, 2, 2,
    { input_shape = { 1, 4, 4, 1 }, name = "crop_size" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "crop size first")
  near(values[1][2][2][1], 6, 1e-6, "crop size last")
  assert_true(tfa.image.CropToSize == tfa.image.crop_to_size)
end)

test("tukey_biweight is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "tukey_labels", "float32")
  local predictions = tf.constant(graph, { 1, 2, 3 }, "tukey_predictions",
    "float32")
  local output = tfa.losses.tukey_biweight(graph, labels, predictions,
    { c = 1, name = "tukey" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Tukey biweight")
  assert_true(tfa.losses.TukeyBiweight == tfa.losses.tukey_biweight)
end)

test("andrews_wave is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "andrews_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 2, 3 }, "andrews_predictions",
    "float32")
  local output = tfa.losses.andrews_wave(graph, labels, predictions,
    { c = 1, name = "andrews" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Andrews wave")
  assert_true(tfa.losses.AndrewsWave == tfa.losses.andrews_wave)
end)

test("fair loss is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "fair_labels", "float32")
  local predictions = tf.constant(graph, { 1, 2, 3 }, "fair_predictions",
    "float32")
  local output = tfa.losses.fair(graph, labels, predictions,
    { c = 1, name = "fair" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Fair loss")
  assert_true(tfa.losses.Fair == tfa.losses.fair)
end)

test("cauchy loss is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "robust_cauchy_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 2, 3 },
    "robust_cauchy_predictions", "float32")
  local output = tfa.losses.cauchy(graph, labels, predictions,
    { c = 1, name = "cauchy" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Cauchy loss")
  assert_true(tfa.losses.Cauchy == tfa.losses.cauchy)
end)

test("geman_mcclure is zero for perfect predictions", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "geman_labels", "float32")
  local predictions = tf.constant(graph, { 1, 2, 3 }, "geman_predictions",
    "float32")
  local output = tfa.losses.geman_mcclure(graph, labels, predictions,
    { c = 1, name = "geman" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Geman-McClure")
  assert_true(tfa.losses.GemanMcClure == tfa.losses.geman_mcclure)
end)

test("ctc loss scores time-major logits", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 0.1, 0.8, 0.1 } },
    { { 0.1, 0.8, 0.1 } }, { { 0.1, 0.1, 0.8 } } }, "ctc_inputs",
    "float32")
  local indices = tf.constant(graph, { { 0, 0 } }, "ctc_indices", "int64")
  local values = tf.constant(graph, { 1 }, "ctc_values", "int32")
  local lengths = tf.constant(graph, { 3 }, "ctc_lengths", "int32")
  local result = tfa.losses.ctc(graph, inputs, indices, values, lengths,
    { name = "ctc" })
  local loss_values = run(graph, {}, result.loss)
  near(loss_values[1], 1.0187747, 1e-5, "CTC loss")
  assert_true(tfa.losses.CTC == tfa.losses.ctc)
end)

test("ctc_greedy_decode collapses repeats", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 0.1, 0.8, 0.1 } },
    { { 0.1, 0.1, 0.8 } }, { { 0.8, 0.1, 0.1 } } }, "greedy_inputs",
    "float32")
  local lengths = tf.constant(graph, { 3 }, "greedy_lengths", "int32")
  local result = tfa.text.ctc_greedy_decode(graph, inputs, lengths,
    { name = "greedy" })
  local session = tf.Session.new(graph)
  local fetched = session:run({}, { result.values, result.shape })
  local shape_values = fetched[2]:totable()
  near(shape_values[1], 1, 0, "greedy batch")
  near(shape_values[2], 2, 0, "greedy steps")
  assert_true(tfa.text.CTCGreedyDecode == tfa.text.ctc_greedy_decode)
  session:close()
end)

test("edit_distance counts substitutions", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "edit_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "edit_truth", "int32")
  local output = tfa.metrics.edit_distance(graph, hypothesis, truth,
    { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "edit_distance" })
  local values = run(graph, {}, output)
  near(values[1], 1, 0, "edit distance")
  assert_true(tfa.metrics.EditDistance == tfa.metrics.edit_distance)
end)

test("word_error_rate normalizes by reference length", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "wer_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "wer_truth", "int32")
  local output = tfa.metrics.word_error_rate(graph, hypothesis, truth,
    { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "wer" })
  local values = run(graph, {}, output)
  near(values[1], 0.5, 1e-6, "word error rate")
  assert_true(tfa.metrics.WordErrorRate == tfa.metrics.word_error_rate)
end)

test("character_error_rate normalizes by max length", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "cer_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "cer_truth", "int32")
  local output = tfa.metrics.character_error_rate(graph, hypothesis, truth,
    { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "cer" })
  local values = run(graph, {}, output)
  near(values[1], 0.5, 1e-6, "character error rate")
  assert_true(tfa.metrics.CharacterErrorRate ==
    tfa.metrics.character_error_rate)
end)

test("ctc_beam_search_decode returns path scores", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 0.1, 0.8, 0.1 } },
    { { 0.1, 0.1, 0.8 } }, { { 0.8, 0.1, 0.1 } } }, "beam_inputs",
    "float32")
  local lengths = tf.constant(graph, { 3 }, "beam_lengths", "int32")
  local result = tfa.text.ctc_beam_search_decode(graph, inputs, lengths,
    { beam_width = 2, top_paths = 2, name = "beam" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.log_probability, result.shape })
  assert_true(values[1] ~= nil and values[2] ~= nil, "beam outputs")
  assert_eq(result.top_paths, 2)
  assert_true(tfa.text.CTCBeamSearchDecode ==
    tfa.text.ctc_beam_search_decode)
  session:close()
end)

test("ctc_decode dispatches greedy decoding", function()
  local graph = tf.Graph.new()
  local inputs = tf.constant(graph, { { { 0.1, 0.8, 0.1 } },
    { { 0.1, 0.1, 0.8 } }, { { 0.8, 0.1, 0.1 } } }, "decode_inputs",
    "float32")
  local lengths = tf.constant(graph, { 3 }, "decode_lengths", "int32")
  local result = tfa.text.ctc_decode(graph, inputs, lengths,
    { method = "greedy", name = "decode" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { result.shape })
  assert_true(values[1] ~= nil, "decoded shape")
  assert_true(tfa.text.CTCDecode == tfa.text.ctc_decode)
  session:close()
end)

test("normalized_edit_distance divides by max length", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "ned_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "ned_truth", "int32")
  local output = tfa.metrics.normalized_edit_distance(graph, hypothesis, truth,
    { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "ned" })
  local values = run(graph, {}, output)
  near(values[1], 0.5, 1e-6, "normalized edit distance")
  assert_true(tfa.metrics.NormalizedEditDistance ==
    tfa.metrics.normalized_edit_distance)
end)

test("sequence_error_rate aliases word error rate", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "ser_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "ser_truth", "int32")
  local output = tfa.metrics.sequence_error_rate(graph, hypothesis, truth,
    { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "ser" })
  local values = run(graph, {}, output)
  near(values[1], 0.5, 1e-6, "sequence error rate")
  assert_true(tfa.metrics.SequenceErrorRate ==
    tfa.metrics.sequence_error_rate)
end)

test("accuracy_at_edit_distance applies a threshold", function()
  local graph = tf.Graph.new()
  local hypothesis = tf.constant(graph, { { 1, 2 } }, "aed_hypothesis",
    "int32")
  local truth = tf.constant(graph, { { 1, 3 } }, "aed_truth", "int32")
  local within = tfa.metrics.accuracy_at_edit_distance(graph, hypothesis,
    truth, 1, { input_shape = { 1, 2 }, truth_shape = { 1, 2 }, name = "aed" })
  local outside = tfa.metrics.accuracy_at_edit_distance(graph, hypothesis,
    truth, 0, { input_shape = { 1, 2 }, truth_shape = { 1, 2 },
      name = "aed_zero" })
  local session = tf.Session.new(graph)
  local values = session:run({}, { within, outside })
  near(values[1]:totable(), 1, 1e-6, "within threshold")
  near(values[2]:totable(), 0, 1e-6, "outside threshold")
  assert_true(tfa.metrics.AccuracyAtEditDistance ==
    tfa.metrics.accuracy_at_edit_distance)
  session:close()
end)

test("box_iou is one for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 2 } }, "box_iou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 2, 2 } },
    "box_iou_predictions", "float32")
  local output = tfa.metrics.box_iou(graph, labels, predictions,
    { name = "box_iou" })
  local values = run(graph, {}, output)
  near(values[1], 1, 1e-6, "box IoU")
  assert_true(tfa.metrics.BoxIOU == tfa.metrics.box_iou)
end)

test("box_accuracy_at_iou applies a threshold", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 2 } }, "box_acc_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 2, 2 } },
    "box_acc_predictions", "float32")
  local output = tfa.metrics.box_accuracy_at_iou(graph, labels, predictions,
    0.5, { name = "box_accuracy" })
  local values = run(graph, {}, output)
  near(values[1], 1, 1e-6, "box accuracy")
  assert_true(tfa.metrics.BoxAccuracyAtIOU == tfa.metrics.box_accuracy_at_iou)
end)

test("box_center_distance is zero for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 2 } }, "box_dist_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 2, 2 } },
    "box_dist_predictions", "float32")
  local output = tfa.metrics.box_center_distance(graph, labels, predictions,
    { name = "box_distance" })
  local values = run(graph, {}, output)
  near(values[1], 0, 1e-6, "box center distance")
  assert_true(tfa.metrics.BoxCenterDistance ==
    tfa.metrics.box_center_distance)
end)

test("box_corner_error is zero for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 2 } }, "box_error_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 2, 2 } },
    "box_error_predictions", "float32")
  local output = tfa.metrics.box_corner_error(graph, labels, predictions,
    { name = "box_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "box corner error")
  assert_true(tfa.metrics.BoxCornerError == tfa.metrics.box_corner_error)
end)

test("box_diou is one for identical boxes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 0, 0, 2, 2 } }, "box_diou_labels",
    "float32")
  local predictions = tf.constant(graph, { { 0, 0, 2, 2 } },
    "box_diou_predictions", "float32")
  local output = tfa.metrics.box_diou(graph, labels, predictions,
    { name = "box_diou" })
  local values = run(graph, {}, output)
  near(values[1], 1, 1e-6, "box DIoU")
  assert_true(tfa.metrics.BoxDIoU == tfa.metrics.box_diou)
end)

test("pad_constant adds zero borders", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "pad_constant_input", "float32")
  local output = tfa.image.pad_constant(graph, input, 1, 1, 1, 1,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_constant" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  near(values[1][1][1][1], 0, 1e-6, "constant border")
  near(values[1][2][2][1], 1, 1e-6, "constant center")
  assert_true(tfa.image.PadConstant == tfa.image.pad_constant)
end)

test("pad_reflect reflects borders", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "pad_reflect_input", "float32")
  local output = tfa.image.pad_reflect(graph, input, 1, 1, 1, 1,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_reflect" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  near(values[1][1][1][1], 4, 1e-6, "reflect corner")
  assert_true(tfa.image.PadReflect == tfa.image.pad_reflect)
end)

test("pad_symmetric repeats edges", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "pad_symmetric_input", "float32")
  local output = tfa.image.pad_symmetric(graph, input, 1, 1, 1, 1,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_symmetric" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  near(values[1][1][1][1], 1, 1e-6, "symmetric corner")
  assert_true(tfa.image.PadSymmetric == tfa.image.pad_symmetric)
end)

test("pad_to_size centers the image", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "pad_size_input", "float32")
  local output = tfa.image.pad_to_size(graph, input, 4, 4,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_size" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 4)
  assert_eq(#values[1][1], 4)
  near(values[1][2][2][1], 1, 1e-6, "padded center")
  assert_true(tfa.image.PadToSize == tfa.image.pad_to_size)
end)

test("pad_to_aspect_ratio expands width", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "pad_ratio_input", "float32")
  local output = tfa.image.pad_to_aspect_ratio(graph, input, 2,
    { input_shape = { 1, 2, 2, 1 }, name = "pad_ratio" })
  local values = run(graph, {}, output)
  assert_eq(#values[1], 2)
  assert_eq(#values[1][1], 4)
  assert_true(tfa.image.PadToAspectRatio == tfa.image.pad_to_aspect_ratio)
end)

test("exponential_decay halves learning rate", function()
  local graph = tf.Graph.new()
  local step = tf.constant(graph, 2, "exp_step", "float32")
  local output = tfa.optimizers.exponential_decay(graph, 1, step, 2, 0.5,
    { name = "exp_decay" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "exponential decay")
end)

test("cosine_decay reaches its minimum", function()
  local graph = tf.Graph.new()
  local step = tf.constant(graph, 2, "cosine_step", "float32")
  local output = tfa.optimizers.cosine_decay(graph, 1, step, 2,
    { name = "cosine_decay" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "cosine decay")
end)

test("polynomial_decay interpolates to the end rate", function()
  local graph = tf.Graph.new()
  local step = tf.constant(graph, 1, "polynomial_step", "float32")
  local output = tfa.optimizers.polynomial_decay(graph, 1, step, 2,
    { name = "polynomial_decay" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "polynomial decay")
end)

test("inverse_time_decay divides by step rate", function()
  local graph = tf.Graph.new()
  local step = tf.constant(graph, 1, "inverse_step", "float32")
  local output = tfa.optimizers.inverse_time_decay(graph, 1, step, 1, 1,
    { name = "inverse_decay" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "inverse time decay")
end)

test("piecewise_constant selects value ranges", function()
  local graph = tf.Graph.new()
  local step = tf.constant(graph, 3, "piecewise_step", "float32")
  local output = tfa.optimizers.piecewise_constant(graph, step, { 2, 4 },
    { 1, 0.5, 0.1 }, { name = "piecewise" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "piecewise constant")
end)

test("LearningRateScheduler applies a schedule", function()
  local graph = tf.Graph.new()
  local loss = tf.constant(graph, 1.5, "scheduler_loss", "float32")
  local session = tf.Session.new(graph)
  local value = session:run({}, { loss })[1]:totable()
  session:close()
  local callback = tfa.callbacks.LearningRateScheduler(function(_epoch, lr)
    return lr * 0.5
  end, { initial_learning_rate = 1 })
  callback.on_train_begin()
  callback.on_epoch_end(0, { loss = value })
  near(callback.learning_rate, 0.5, 1e-9, "scheduled learning rate")
end)

test("ReduceLROnPlateau reduces after stagnation", function()
  local callback = tfa.callbacks.ReduceLROnPlateau(
    { initial_learning_rate = 1, patience = 0, factor = 0.5 })
  callback.on_train_begin()
  callback.on_epoch_end(0, { loss = 1 })
  callback.on_epoch_end(1, { loss = 2 })
  near(callback.learning_rate, 0.5, 1e-9, "plateau learning rate")
  near(callback.reductions, 1, 0, "plateau reductions")
end)

test("TensorBoard writes metric rows", function()
  local graph = tf.Graph.new()
  local loss = tf.constant(graph, 1.25, "tensorboard_loss", "float32")
  local session = tf.Session.new(graph)
  local value = session:run({}, { loss })[1]:totable()
  session:close()
  local path = "tests/.tensorboard_callback_test.csv"
  local callback = tfa.callbacks.TensorBoard(".",
    { filename = path })
  callback.on_train_begin()
  callback.on_epoch_end(0, { loss = value })
  callback.on_train_end()
  near(callback.rows, 1, 0, "TensorBoard rows")
  local file = assert(io.open(path, "r"))
  local contents = file:read("*a")
  file:close()
  os.remove(path)
  assert_true(contents:find("epoch,metric,value", 1, true) ~= nil,
    "TensorBoard header")
  assert_true(contents:find("loss", 1, true) ~= nil, "TensorBoard metric")
end)

test("WarmupScheduler ramps the learning rate", function()
  local callback = tfa.callbacks.WarmupScheduler(
    { learning_rate = 1, warmup_epochs = 2 })
  callback.on_train_begin()
  callback.on_epoch_end(0, {})
  near(callback.learning_rate, 0.5, 1e-9, "warmup learning rate")
end)

test("CosineAnnealingScheduler reaches the minimum", function()
  local callback = tfa.callbacks.CosineAnnealingScheduler(
    { learning_rate = 1, period = 2 })
  callback.on_train_begin()
  callback.on_epoch_end(2, {})
  near(callback.learning_rate, 0, 1e-9, "cosine annealing")
end)

test("forecast_bias averages residuals", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "bias_labels", "float32")
  local predictions = tf.constant(graph, { 1, 1, 1 }, "bias_predictions",
    "float32")
  local output = tfa.metrics.forecast_bias(graph, labels, predictions,
    { input_shape = { 3 }, name = "forecast_bias" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "forecast bias")
  assert_true(tfa.metrics.ForecastBias == tfa.metrics.forecast_bias)
end)

test("theil_u compares rmse to scale", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "theil_labels", "float32")
  local predictions = tf.constant(graph, { 1, 1, 1 }, "theil_predictions",
    "float32")
  local output = tfa.metrics.theil_u(graph, labels, predictions,
    { input_shape = { 3 }, name = "theil_u" })
  local value = run(graph, {}, output)
  near(value, 0.4085106, 1e-6, "Theil U")
  assert_true(tfa.metrics.TheilU == tfa.metrics.theil_u)
end)

test("durbin_watson measures residual autocorrelation", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "dw_labels", "float32")
  local predictions = tf.constant(graph, { 1, 1, 1 }, "dw_predictions",
    "float32")
  local output = tfa.metrics.durbin_watson(graph, labels, predictions,
    { input_shape = { 3 }, name = "durbin_watson" })
  local value = run(graph, {}, output)
  near(value, 0.4, 1e-6, "Durbin-Watson")
  assert_true(tfa.metrics.DurbinWatson == tfa.metrics.durbin_watson)
end)

test("lag_one_autocorrelation measures residual lag", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "lag_labels", "float32")
  local predictions = tf.constant(graph, { 1, 1, 1 }, "lag_predictions",
    "float32")
  local output = tfa.metrics.lag_one_autocorrelation(graph, labels, predictions,
    { input_shape = { 3 }, name = "lag_one" })
  local value = run(graph, {}, output)
  near(value, 0.4, 1e-6, "lag-one autocorrelation")
  assert_true(tfa.metrics.LagOneAutocorrelation ==
    tfa.metrics.lag_one_autocorrelation)
end)

test("tracking_signal sums residuals over mae", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 2, 3 }, "tracking_labels", "float32")
  local predictions = tf.constant(graph, { 1, 1, 1 }, "tracking_predictions",
    "float32")
  local output = tfa.metrics.tracking_signal(graph, labels, predictions,
    { input_shape = { 3 }, name = "tracking_signal" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "tracking signal")
  assert_true(tfa.metrics.TrackingSignal == tfa.metrics.tracking_signal)
end)

test("distillation is zero for matching logits", function()
  local graph = tf.Graph.new()
  local teacher = tf.constant(graph, { { 2, 0 }, { 0, 2 } },
    "distill_teacher", "float32")
  local student = tf.constant(graph, { { 2, 0 }, { 0, 2 } },
    "distill_student", "float32")
  local output = tfa.losses.distillation(graph, teacher, student,
    { temperature = 2, name = "distillation" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "distillation")
  assert_true(tfa.losses.Distillation == tfa.losses.distillation)
end)

test("soft_target_crossentropy scores soft labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "soft_labels",
    "float32")
  local logits = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "soft_logits",
    "float32")
  local output = tfa.losses.soft_target_crossentropy(graph, labels, logits,
    { name = "soft_target" })
  local value = run(graph, {}, output)
  near(value, 0.126928, 1e-6, "soft target crossentropy")
  assert_true(tfa.losses.SoftTargetCrossentropy ==
    tfa.losses.soft_target_crossentropy)
end)

test("feature_distillation is zero for equal features", function()
  local graph = tf.Graph.new()
  local teacher = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "feature_teacher", "float32")
  local student = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "feature_student", "float32")
  local output = tfa.losses.feature_distillation(graph, teacher, student,
    { name = "feature_distillation" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "feature distillation")
  assert_true(tfa.losses.FeatureDistillation ==
    tfa.losses.feature_distillation)
end)

test("attention_transfer is zero for equal maps", function()
  local graph = tf.Graph.new()
  local teacher = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "attention_teacher", "float32")
  local student = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "attention_student", "float32")
  local output = tfa.losses.attention_transfer(graph, teacher, student,
    { input_shape = { 1, 2, 2, 1 }, name = "attention_transfer" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "attention transfer")
  assert_true(tfa.losses.AttentionTransfer ==
    tfa.losses.attention_transfer)
end)

test("relational_distillation is zero for equal relations", function()
  local graph = tf.Graph.new()
  local teacher = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "relation_teacher", "float32")
  local student = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "relation_student", "float32")
  local output = tfa.losses.relational_distillation(graph, teacher, student,
    { input_shape = { 2, 2 }, name = "relational_distillation" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "relational distillation")
  assert_true(tfa.losses.RelationalDistillation ==
    tfa.losses.relational_distillation)
end)

test("categorical_dice is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "cat_dice_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "cat_dice_predictions",
    "float32")
  local output = tfa.losses.categorical_dice(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_dice" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "categorical dice")
  assert_true(tfa.losses.CategoricalDice == tfa.losses.categorical_dice)
end)

test("categorical_jaccard is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "cat_jaccard_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "cat_jaccard_predictions",
    "float32")
  local output = tfa.losses.categorical_jaccard(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_jaccard" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "categorical jaccard")
  assert_true(tfa.losses.CategoricalJaccard ==
    tfa.losses.categorical_jaccard)
end)

test("categorical_tversky is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "cat_tversky_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "cat_tversky_predictions",
    "float32")
  local output = tfa.losses.categorical_tversky(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_tversky" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "categorical tversky")
  assert_true(tfa.losses.CategoricalTversky ==
    tfa.losses.categorical_tversky)
end)

test("categorical_focal_tversky is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "cat_focal_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "cat_focal_predictions",
    "float32")
  local output = tfa.losses.categorical_focal_tversky(graph, labels,
    predictions, { input_shape = { 3, 3 }, name = "categorical_focal" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "categorical focal tversky")
  assert_true(tfa.losses.CategoricalFocalTversky ==
    tfa.losses.categorical_focal_tversky)
end)

test("categorical_sensitivity is zero for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "cat_sensitivity_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "cat_sensitivity_predictions",
    "float32")
  local output = tfa.losses.categorical_sensitivity(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_sensitivity" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "categorical sensitivity")
  assert_true(tfa.losses.CategoricalSensitivity ==
    tfa.losses.categorical_sensitivity)
end)

test("categorical_dice is one for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_dice_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "metric_dice_predictions",
    "float32")
  local output = tfa.metrics.categorical_dice(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_dice_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "categorical dice metric")
  assert_true(tfa.metrics.CategoricalDice == tfa.metrics.categorical_dice)
end)

test("categorical_jaccard is one for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_jaccard_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "metric_jaccard_predictions",
    "float32")
  local output = tfa.metrics.categorical_jaccard(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_jaccard_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "categorical jaccard metric")
  assert_true(tfa.metrics.CategoricalJaccard ==
    tfa.metrics.categorical_jaccard)
end)

test("categorical_tversky is one for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_tversky_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, "metric_tversky_predictions",
    "float32")
  local output = tfa.metrics.categorical_tversky(graph, labels, predictions,
    { input_shape = { 3, 3 }, name = "categorical_tversky_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "categorical tversky metric")
  assert_true(tfa.metrics.CategoricalTversky ==
    tfa.metrics.categorical_tversky)
end)

test("categorical_sensitivity is one for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_sensitivity_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_sensitivity_predictions", "float32")
  local output = tfa.metrics.categorical_sensitivity(graph, labels,
    predictions, { input_shape = { 3, 3 }, name = "categorical_sensitivity_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "categorical sensitivity metric")
  assert_true(tfa.metrics.CategoricalSensitivity ==
    tfa.metrics.categorical_sensitivity)
end)

test("categorical_specificity is one for perfect masks", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_specificity_labels", "float32")
  local predictions = tf.constant(graph,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    "metric_specificity_predictions", "float32")
  local output = tfa.metrics.categorical_specificity(graph, labels,
    predictions, { input_shape = { 3, 3 }, name = "categorical_specificity_metric" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "categorical specificity metric")
  assert_true(tfa.metrics.CategoricalSpecificity ==
    tfa.metrics.categorical_specificity)
end)

test("affine_transform preserves identity images", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "affine_input", "float32")
  local output = tfa.image.affine_transform(graph, input,
    { { 1, 0, 0 }, { 0, 1, 0 } },
    { input_shape = { 1, 2, 2, 1 }, name = "affine" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "affine first")
  near(values[1][2][2][1], 4, 1e-6, "affine last")
  assert_true(tfa.image.AffineTransform == tfa.image.affine_transform)
end)

test("perspective_transform preserves identity images", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "perspective_input", "float32")
  local output = tfa.image.perspective_transform(graph, input,
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { input_shape = { 1, 2, 2, 1 }, name = "perspective" })
  local values = run(graph, {}, output)
  near(values[1][1][1][1], 1, 1e-6, "perspective first")
  near(values[1][2][2][1], 4, 1e-6, "perspective last")
  assert_true(tfa.image.PerspectiveTransform ==
    tfa.image.perspective_transform)
end)

test("translation_matrix embeds offsets", function()
  local matrix = tfa.image.translation_matrix(2, 3)
  near(matrix[1][3], 2, 0, "translation x")
  near(matrix[2][3], 3, 0, "translation y")
  near(matrix[3][3], 1, 0, "translation homogeneous")
  assert_true(tfa.image.TranslationMatrix == tfa.image.translation_matrix)
end)

test("rotation_matrix encodes rotation", function()
  local matrix = tfa.image.rotation_matrix(0)
  near(matrix[1][1], 1, 1e-9, "rotation cosine")
  near(matrix[2][2], 1, 1e-9, "rotation cosine y")
  near(matrix[1][2], 0, 1e-9, "rotation sine")
  assert_true(tfa.image.RotationMatrix == tfa.image.rotation_matrix)
end)

test("affine_matrix combines scale and translation", function()
  local matrix = tfa.image.affine_matrix({ scale_x = 2, translation_y = 1 })
  near(matrix[1][1], 2, 1e-9, "affine scale")
  near(matrix[2][3], 1, 1e-9, "affine translation")
  assert_true(tfa.image.AffineMatrix == tfa.image.affine_matrix)
end)

test("bpr loss scores positive pairs", function()
  local graph = tf.Graph.new()
  local positive = tf.constant(graph, { 1 }, "bpr_positive", "float32")
  local negative = tf.constant(graph, { 0 }, "bpr_negative", "float32")
  local output = tfa.losses.bpr(graph, positive, negative, { name = "bpr" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "BPR loss")
  assert_true(tfa.losses.BPR == tfa.losses.bpr)
end)

test("hinge_rank loss is zero when margin is met", function()
  local graph = tf.Graph.new()
  local positive = tf.constant(graph, { 1 }, "hinge_positive", "float32")
  local negative = tf.constant(graph, { 0 }, "hinge_negative", "float32")
  local output = tfa.losses.hinge_rank(graph, positive, negative,
    { margin = 1, name = "hinge_rank" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "hinge rank")
  assert_true(tfa.losses.HingeRank == tfa.losses.hinge_rank)
end)

test("ranknet loss matches logistic ranking", function()
  local graph = tf.Graph.new()
  local positive = tf.constant(graph, { 1 }, "ranknet_positive", "float32")
  local negative = tf.constant(graph, { 0 }, "ranknet_negative", "float32")
  local output = tfa.losses.ranknet(graph, positive, negative,
    { name = "ranknet" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "ranknet")
  assert_true(tfa.losses.RankNet == tfa.losses.ranknet)
end)

test("listwise_softmax scores relevance", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "listwise_labels",
    "float32")
  local scores = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "listwise_scores",
    "float32")
  local output = tfa.losses.listwise_softmax(graph, labels, scores,
    { name = "listwise" })
  local value = run(graph, {}, output)
  near(value, 0.126928, 1e-6, "listwise softmax")
  assert_true(tfa.losses.ListwiseSoftmax == tfa.losses.listwise_softmax)
end)

test("soft_ndcg rewards relevant scores", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ndcg_labels",
    "float32")
  local scores = tf.constant(graph, { { 2, 0 }, { 0, 2 } }, "ndcg_scores",
    "float32")
  local output = tfa.losses.soft_ndcg(graph, labels, scores,
    { name = "soft_ndcg" })
  local value = run(graph, {}, output)
  near(value, 0.119203, 1e-6, "soft NDCG")
  assert_true(tfa.losses.SoftNDCG == tfa.losses.soft_ndcg)
end)

test("nt_xent is near zero for matching views", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "nt_first",
    "float32")
  local second = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "nt_second",
    "float32")
  local output = tfa.losses.nt_xent(graph, first, second,
    { input_shape = { 2, 2 }, temperature = 0.1, name = "nt_xent" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-3, "NT-Xent")
  assert_true(tfa.losses.NTXent == tfa.losses.nt_xent)
end)

test("barlow_twins returns a non-negative loss", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "barlow_first",
    "float32")
  local second = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "barlow_second",
    "float32")
  local output = tfa.losses.barlow_twins(graph, first, second,
    { input_shape = { 2, 2 }, name = "barlow" })
  local value = run(graph, {}, output)
  assert_true(value >= 0, "Barlow twins loss")
  assert_true(tfa.losses.BarlowTwins == tfa.losses.barlow_twins)
end)

test("vicreg_invariance is zero for equal views", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "vic_inv_first",
    "float32")
  local second = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "vic_inv_second",
    "float32")
  local output = tfa.losses.vicreg_invariance(graph, first, second,
    { name = "vic_invariance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "VICReg invariance")
  assert_true(tfa.losses.VICRegInvariance == tfa.losses.vicreg_invariance)
end)

test("vicreg_variance rewards unit variance", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "vic_var_first",
    "float32")
  local second = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "vic_var_second",
    "float32")
  local output = tfa.losses.vicreg_variance(graph, first, second,
    { name = "vic_variance" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-3, "VICReg variance")
  assert_true(tfa.losses.VICRegVariance == tfa.losses.vicreg_variance)
end)

test("vicreg_covariance returns a non-negative loss", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "vic_cov_first",
    "float32")
  local second = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "vic_cov_second",
    "float32")
  local output = tfa.losses.vicreg_covariance(graph, first, second,
    { input_shape = { 2, 2 }, name = "vic_covariance" })
  local value = run(graph, {}, output)
  assert_true(value >= 0, "VICReg covariance")
  assert_true(tfa.losses.VICRegCovariance == tfa.losses.vicreg_covariance)
end)

test("ordinal_binary scores threshold targets", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "ordinal_labels", "int32")
  local logits = tf.constant(graph, { { -2, -2 }, { 2, -2 }, { 2, 2 } },
    "ordinal_logits", "float32")
  local output = tfa.losses.ordinal_binary(graph, labels, logits,
    { input_shape = { 3, 2 }, name = "ordinal_binary" })
  local value = run(graph, {}, output)
  near(value, 0.126928, 1e-6, "ordinal binary")
  assert_true(tfa.losses.OrdinalBinary == tfa.losses.ordinal_binary)
end)

test("ordinal_mse scores threshold probabilities", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "ordinal_mse_labels",
    "int32")
  local logits = tf.constant(graph, { { -2, -2 }, { 2, -2 }, { 2, 2 } },
    "ordinal_mse_logits", "float32")
  local output = tfa.losses.ordinal_mse(graph, labels, logits,
    { input_shape = { 3, 2 }, name = "ordinal_mse" })
  local value = run(graph, {}, output)
  near(value, 0.014209, 1e-6, "ordinal MSE")
  assert_true(tfa.losses.OrdinalMSE == tfa.losses.ordinal_mse)
end)

test("coral adds a monotonic penalty", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "coral_labels", "int32")
  local logits = tf.constant(graph, { { -2, -2 }, { 2, -2 }, { 2, 2 } },
    "coral_logits", "float32")
  local output = tfa.losses.coral(graph, labels, logits,
    { input_shape = { 3, 2 }, name = "coral" })
  local value = run(graph, {}, output)
  near(value, 0.126928, 1e-6, "CORAL")
  assert_true(tfa.losses.CORAL == tfa.losses.coral)
end)

test("earth_mover sums threshold differences", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "emd_labels", "int32")
  local logits = tf.constant(graph, { { -2, -2 }, { 2, -2 }, { 2, 2 } },
    "emd_logits", "float32")
  local output = tfa.losses.earth_mover(graph, labels, logits,
    { input_shape = { 3, 2 }, name = "earth_mover" })
  local value = run(graph, {}, output)
  near(value, 0.238406, 1e-6, "earth mover")
  assert_true(tfa.losses.EarthMover == tfa.losses.earth_mover)
end)

test("ordinal_ce scores class probabilities", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "ordinal_ce_labels",
    "int32")
  local logits = tf.constant(graph, { { -2, -2 }, { 2, -2 }, { 2, 2 } },
    "ordinal_ce_logits", "float32")
  local output = tfa.losses.ordinal_ce(graph, labels, logits,
    { input_shape = { 3, 2 }, name = "ordinal_ce" })
  local value = run(graph, {}, output)
  near(value, 0.175399, 1e-6, "ordinal CE")
  assert_true(tfa.losses.OrdinalCE == tfa.losses.ordinal_ce)
end)

test("rand_index is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "rand_truth", "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "rand_pred", "int32")
  local output = tfa.metrics.rand_index(graph, truth, pred,
    { input_shape = { 4 }, name = "rand_index" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "rand index")
  assert_true(tfa.metrics.RandIndex == tfa.metrics.rand_index)
end)

test("pairwise_f1 is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "pair_f1_truth", "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "pair_f1_pred", "int32")
  local output = tfa.metrics.pairwise_f1(graph, truth, pred,
    { input_shape = { 4 }, name = "pairwise_f1" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "pairwise F1")
  assert_true(tfa.metrics.PairwiseF1 == tfa.metrics.pairwise_f1)
end)

test("adjusted_rand_index is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "ari_truth", "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "ari_pred", "int32")
  local output = tfa.metrics.adjusted_rand_index(graph, truth, pred,
    { input_shape = { 4 }, num_true_classes = 2, num_pred_classes = 2,
      name = "ari" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "adjusted Rand index")
  assert_true(tfa.metrics.AdjustedRandIndex ==
    tfa.metrics.adjusted_rand_index)
end)

test("homogeneity is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "homogeneity_truth",
    "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "homogeneity_pred", "int32")
  local output = tfa.metrics.homogeneity(graph, truth, pred,
    { input_shape = { 4 }, num_true_classes = 2, num_pred_classes = 2,
      name = "homogeneity" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "homogeneity")
  assert_true(tfa.metrics.Homogeneity == tfa.metrics.homogeneity)
end)

test("completeness is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "completeness_truth",
    "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "completeness_pred",
    "int32")
  local output = tfa.metrics.completeness(graph, truth, pred,
    { input_shape = { 4 }, num_true_classes = 2, num_pred_classes = 2,
      name = "completeness" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "completeness")
  assert_true(tfa.metrics.Completeness == tfa.metrics.completeness)
end)

test("v_measure is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "v_truth", "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "v_pred", "int32")
  local output = tfa.metrics.v_measure(graph, truth, pred,
    { input_shape = { 4 }, num_true_classes = 2, num_pred_classes = 2,
      name = "v_measure" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "V-measure")
  assert_true(tfa.metrics.VMeasure == tfa.metrics.v_measure)
end)

test("fowlkes_mallows_score is one for perfect clustering", function()
  local graph = tf.Graph.new()
  local truth = tf.constant(graph, { 0, 0, 1, 1 }, "fmi_truth", "int32")
  local pred = tf.constant(graph, { 0, 0, 1, 1 }, "fmi_pred", "int32")
  local output = tfa.metrics.fowlkes_mallows_score(graph, truth, pred,
    { input_shape = { 4 }, name = "fmi" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "Fowlkes-Mallows")
  assert_true(tfa.metrics.FowlkesMallowsScore ==
    tfa.metrics.fowlkes_mallows_score)
end)

test("calinski_harabasz_index rewards separation", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 10, 10 },
    { 10, 11 } }, "ch_features", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ch_labels", "int32")
  local output = tfa.metrics.calinski_harabasz_index(graph, features, labels,
    { input_shape = { 4, 2 }, num_pred_classes = 2, name = "ch" })
  local value = run(graph, {}, output)
  near(value, 400, 1e-3, "Calinski-Harabasz")
  assert_true(tfa.metrics.CalinskiHarabaszIndex ==
    tfa.metrics.calinski_harabasz_index)
end)

test("davies_bouldin_index measures compact clusters", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 10, 10 },
    { 10, 11 } }, "db_features", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "db_labels", "int32")
  local output = tfa.metrics.davies_bouldin_index(graph, features, labels,
    { input_shape = { 4, 2 }, num_pred_classes = 2, name = "db" })
  local value = run(graph, {}, output)
  near(value, 0.0707107, 1e-6, "Davies-Bouldin")
  assert_true(tfa.metrics.DaviesBouldinIndex ==
    tfa.metrics.davies_bouldin_index)
end)

test("silhouette_score rewards separated clusters", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 10, 10 },
    { 10, 11 } }, "silhouette_features", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "silhouette_labels",
    "int32")
  local output = tfa.metrics.silhouette_score(graph, features, labels,
    { input_shape = { 4, 2 }, num_pred_classes = 2, name = "silhouette" })
  local value = run(graph, {}, output)
  near(value, 0.92929, 1e-5, "silhouette")
  assert_true(tfa.metrics.SilhouetteScore == tfa.metrics.silhouette_score)
end)

test("cosface matches cosine softmax without margin", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "cosface_labels", "int32")
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "cosface_embeddings", "float32")
  local weights = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "cosface_weights",
    "float32")
  local output = tfa.losses.cosface(graph, labels, embeddings, weights,
    { input_shape = { 2, 2 }, num_classes = 2, scale = 1, margin = 0,
      name = "cosface" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "CosFace")
  assert_true(tfa.losses.CosFace == tfa.losses.cosface)
end)

test("arcface matches cosine softmax without margin", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "arcface_labels", "int32")
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "arcface_embeddings", "float32")
  local weights = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "arcface_weights",
    "float32")
  local output = tfa.losses.arcface(graph, labels, embeddings, weights,
    { input_shape = { 2, 2 }, num_classes = 2, scale = 1, margin = 0,
      name = "arcface" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "ArcFace")
  assert_true(tfa.losses.ArcFace == tfa.losses.arcface)
end)

test("sphereface matches cosine softmax with unit margin", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "sphereface_labels", "int32")
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "sphereface_embeddings", "float32")
  local weights = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "sphereface_weights", "float32")
  local output = tfa.losses.sphereface(graph, labels, embeddings, weights,
    { input_shape = { 2, 2 }, num_classes = 2, scale = 1, margin = 1,
      name = "sphereface" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "SphereFace")
  assert_true(tfa.losses.SphereFace == tfa.losses.sphereface)
end)

test("angular_softmax scales cosine logits", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "angular_labels", "int32")
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "angular_embeddings", "float32")
  local weights = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "angular_weights", "float32")
  local output = tfa.losses.angular_softmax(graph, labels, embeddings, weights,
    { input_shape = { 2, 2 }, num_classes = 2, scale = 1, name = "angular" })
  local value = run(graph, {}, output)
  near(value, 0.3132617, 1e-6, "angular softmax")
  assert_true(tfa.losses.AngularSoftmax == tfa.losses.angular_softmax)
end)

test("center loss measures distance to class centers", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "center_labels", "int32")
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "center_embeddings", "float32")
  local centers = tf.constant(graph, { { 0, 0 }, { 0, 0 } }, "centers",
    "float32")
  local output = tfa.losses.center(graph, labels, embeddings,
    { input_shape = { 2, 2 }, num_classes = 2, centers = centers,
      name = "center" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "center loss")
  assert_true(tfa.losses.Center == tfa.losses.center)
end)

test("macro_precision averages class precision", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "macro_p_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "macro_p_predictions", "int32")
  local output = tfa.metrics.macro_precision(graph, labels, predictions,
    { num_classes = 2, name = "macro_precision" })
  local value = run(graph, {}, output)
  near(value, 5 / 6, 1e-6, "macro precision")
  assert_true(tfa.metrics.MacroPrecision == tfa.metrics.macro_precision)
end)

test("macro_recall averages class recall", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "macro_r_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "macro_r_predictions", "int32")
  local output = tfa.metrics.macro_recall(graph, labels, predictions,
    { num_classes = 2, name = "macro_recall" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "macro recall")
  assert_true(tfa.metrics.MacroRecall == tfa.metrics.macro_recall)
end)

test("weighted_precision weights by support", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "weighted_p_labels",
    "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "weighted_p_predictions", "int32")
  local output = tfa.metrics.weighted_precision(graph, labels, predictions,
    { num_classes = 2, name = "weighted_precision" })
  local value = run(graph, {}, output)
  near(value, 5 / 6, 1e-6, "weighted precision")
  assert_true(tfa.metrics.WeightedPrecision == tfa.metrics.weighted_precision)
end)

test("weighted_recall weights by support", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "weighted_r_labels",
    "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "weighted_r_predictions", "int32")
  local output = tfa.metrics.weighted_recall(graph, labels, predictions,
    { num_classes = 2, name = "weighted_recall" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "weighted recall")
  assert_true(tfa.metrics.WeightedRecall == tfa.metrics.weighted_recall)
end)

test("micro_f1 aggregates global counts", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "micro_labels", "int32")
  local predictions = tf.constant(graph, { 0, 1, 1, 1 },
    "micro_predictions", "int32")
  local output = tfa.metrics.micro_f1(graph, labels, predictions,
    { num_classes = 2, name = "micro_f1" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "micro F1")
  assert_true(tfa.metrics.MicroF1 == tfa.metrics.micro_f1)
end)

test("multilabel_micro_precision aggregates all classes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "micro_p_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "micro_p_predictions", "float32")
  local output = tfa.metrics.multilabel_micro_precision(graph, labels,
    predictions, { name = "micro_precision" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "multilabel micro precision")
  assert_true(tfa.metrics.MultilabelMicroPrecision ==
    tfa.metrics.multilabel_micro_precision)
end)

test("multilabel_micro_recall aggregates all classes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "micro_r_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "micro_r_predictions", "float32")
  local output = tfa.metrics.multilabel_micro_recall(graph, labels,
    predictions, { name = "micro_recall" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "multilabel micro recall")
  assert_true(tfa.metrics.MultilabelMicroRecall ==
    tfa.metrics.multilabel_micro_recall)
end)

test("multilabel_micro_f1 aggregates global counts", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "micro_f_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "micro_f_predictions", "float32")
  local output = tfa.metrics.multilabel_micro_f1(graph, labels, predictions,
    { name = "micro_f1" })
  local value = run(graph, {}, output)
  near(value, 0.8, 1e-6, "multilabel micro F1")
  assert_true(tfa.metrics.MultilabelMicroF1 ==
    tfa.metrics.multilabel_micro_f1)
end)

test("multilabel_weighted_precision weights classes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "weighted_p_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "weighted_p_predictions", "float32")
  local output = tfa.metrics.multilabel_weighted_precision(graph, labels,
    predictions, { name = "weighted_precision" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "multilabel weighted precision")
  assert_true(tfa.metrics.MultilabelWeightedPrecision ==
    tfa.metrics.multilabel_weighted_precision)
end)

test("multilabel_weighted_recall weights classes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "weighted_r_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "weighted_r_predictions", "float32")
  local output = tfa.metrics.multilabel_weighted_recall(graph, labels,
    predictions, { name = "weighted_recall" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "multilabel weighted recall")
  assert_true(tfa.metrics.MultilabelWeightedRecall ==
    tfa.metrics.multilabel_weighted_recall)
end)

test("bce_with_logits is stable for confident logits", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 } }, "bce_logits_labels",
    "float32")
  local logits = tf.constant(graph, { { 10, -10 } }, "bce_logits_input",
    "float32")
  local output = tfa.losses.bce_with_logits(graph, labels, logits,
    { name = "bce_logits" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "BCE with logits")
  assert_true(tfa.losses.BCEWithLogits == tfa.losses.bce_with_logits)
end)

test("class_balanced_bce applies positive weights", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 } }, "balanced_bce_labels",
    "float32")
  local logits = tf.constant(graph, { { 10, -10 } }, "balanced_bce_logits",
    "float32")
  local output = tfa.losses.class_balanced_bce(graph, labels, logits,
    { positive_weights = { 1, 2 }, name = "balanced_bce" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "class-balanced BCE")
  assert_true(tfa.losses.ClassBalancedBCE == tfa.losses.class_balanced_bce)
end)

test("asymmetric_focal penalizes confident errors", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 } }, "asl_labels", "float32")
  local logits = tf.constant(graph, { { 10, -10 } }, "asl_logits", "float32")
  local output = tfa.losses.asymmetric_focal(graph, labels, logits,
    { name = "asl" })
  local value = run(graph, {}, output)
  assert_true(value < 0.1, "asymmetric focal")
  assert_true(tfa.losses.AsymmetricFocal == tfa.losses.asymmetric_focal)
end)

test("multilabel_soft_margin is zero for confident labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 } }, "margin_labels", "float32")
  local logits = tf.constant(graph, { { 10, -10 } }, "margin_logits",
    "float32")
  local output = tfa.losses.multilabel_soft_margin(graph, labels, logits,
    { name = "soft_margin" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "multilabel soft margin")
  assert_true(tfa.losses.MultilabelSoftMargin ==
    tfa.losses.multilabel_soft_margin)
end)

test("focal_bce is near zero for confident labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 } }, "focal_bce_labels",
    "float32")
  local logits = tf.constant(graph, { { 10, -10 } }, "focal_bce_logits",
    "float32")
  local output = tfa.losses.focal_bce(graph, labels, logits,
    { name = "focal_bce" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "focal BCE")
  assert_true(tfa.losses.FocalBCE == tfa.losses.focal_bce)
end)

test("multilabel_specificity averages class specificity", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "spec_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "spec_predictions", "float32")
  local output = tfa.metrics.multilabel_specificity(graph, labels, predictions,
    { name = "specificity" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "multilabel specificity")
  assert_true(tfa.metrics.MultilabelSpecificity ==
    tfa.metrics.multilabel_specificity)
end)

test("multilabel_balanced_accuracy averages recalls", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "balanced_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "balanced_predictions", "float32")
  local output = tfa.metrics.multilabel_balanced_accuracy(graph, labels,
    predictions, { name = "balanced_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "multilabel balanced accuracy")
  assert_true(tfa.metrics.MultilabelBalancedAccuracy ==
    tfa.metrics.multilabel_balanced_accuracy)
end)

test("multilabel_prevalence measures positive rate", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "prevalence_labels", "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "prevalence_predictions", "float32")
  local output = tfa.metrics.multilabel_prevalence(graph, labels, predictions,
    { name = "prevalence" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "multilabel prevalence")
  assert_true(tfa.metrics.MultilabelPrevalence ==
    tfa.metrics.multilabel_prevalence)
end)

test("multilabel_accuracy_per_class averages accuracy", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "class_acc_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "class_acc_predictions", "float32")
  local output = tfa.metrics.multilabel_accuracy_per_class(graph, labels,
    predictions, { name = "class_accuracy" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "multilabel class accuracy")
  assert_true(tfa.metrics.MultilabelAccuracyPerClass ==
    tfa.metrics.multilabel_accuracy_per_class)
end)

test("multilabel_false_positive_rate averages rates", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "fpr_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "fpr_predictions", "float32")
  local output = tfa.metrics.multilabel_false_positive_rate(graph, labels,
    predictions, { name = "false_positive_rate" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "multilabel false positive rate")
  assert_true(tfa.metrics.MultilabelFalsePositiveRate ==
    tfa.metrics.multilabel_false_positive_rate)
end)

test("multilabel_negative_predictive_value averages NPV", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "npv_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "npv_predictions", "float32")
  local output = tfa.metrics.multilabel_negative_predictive_value(graph, labels,
    predictions, { name = "npv" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "multilabel NPV")
  assert_true(tfa.metrics.MultilabelNegativePredictiveValue ==
    tfa.metrics.multilabel_negative_predictive_value)
end)

test("multilabel_false_discovery_rate averages FDR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "fdr_m_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "fdr_m_predictions", "float32")
  local output = tfa.metrics.multilabel_false_discovery_rate(graph, labels,
    predictions, { name = "fdr_metric" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "multilabel FDR")
  assert_true(tfa.metrics.MultilabelFalseDiscoveryRate ==
    tfa.metrics.multilabel_false_discovery_rate)
end)

test("multilabel_false_omission_rate averages FOR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "for_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "for_predictions", "float32")
  local output = tfa.metrics.multilabel_false_omission_rate(graph, labels,
    predictions, { name = "for_metric" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "multilabel FOR")
  assert_true(tfa.metrics.MultilabelFalseOmissionRate ==
    tfa.metrics.multilabel_false_omission_rate)
end)

test("multilabel_markedness combines precision and omission", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "marked_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "marked_predictions", "float32")
  local output = tfa.metrics.multilabel_markedness(graph, labels, predictions,
    { name = "markedness" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "multilabel markedness")
  assert_true(tfa.metrics.MultilabelMarkedness ==
    tfa.metrics.multilabel_markedness)
end)

test("multilabel_informedness combines recall and specificity", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "informed_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 1 }, { 0, 1 } },
    "informed_predictions", "float32")
  local output = tfa.metrics.multilabel_informedness(graph, labels,
    predictions, { name = "informedness" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "multilabel informedness")
  assert_true(tfa.metrics.MultilabelInformedness ==
    tfa.metrics.multilabel_informedness)
end)

test("prediction_interval_coverage is one inside intervals", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "coverage_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "coverage_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "coverage_upper", "float32")
  local output = tfa.metrics.prediction_interval_coverage(graph, labels, lower,
    upper, { name = "coverage" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "interval coverage")
  assert_true(tfa.metrics.PredictionIntervalCoverage ==
    tfa.metrics.prediction_interval_coverage)
end)

test("average_interval_width measures interval width", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "width_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "width_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "width_upper", "float32")
  local output = tfa.metrics.average_interval_width(graph, labels, lower, upper,
    { name = "width" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "interval width")
  assert_true(tfa.metrics.AverageIntervalWidth ==
    tfa.metrics.average_interval_width)
end)

test("interval_penalty is zero inside intervals", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "penalty_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "penalty_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "penalty_upper", "float32")
  local output = tfa.metrics.interval_penalty(graph, labels, lower, upper,
    { name = "penalty" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "interval penalty")
  assert_true(tfa.metrics.IntervalPenalty == tfa.metrics.interval_penalty)
end)

test("interval_score is zero for exact intervals", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "score_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "score_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "score_upper", "float32")
  local output = tfa.metrics.interval_score(graph, labels, lower, upper,
    { alpha = 0.1, name = "score" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "interval score")
  assert_true(tfa.metrics.IntervalScore == tfa.metrics.interval_score)
end)

test("coverage_error measures distance from nominal", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "error_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "error_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "error_upper", "float32")
  local output = tfa.metrics.coverage_error(graph, labels, lower, upper,
    { alpha = 0.1, name = "coverage_error" })
  local value = run(graph, {}, output)
  near(value, 0.1, 1e-6, "coverage error")
  assert_true(tfa.metrics.CoverageError == tfa.metrics.coverage_error)
end)

test("quantile_loss is zero for perfect quantiles", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "quantile_labels",
    "float32")
  local predictions = tf.constant(graph, { 0, 1, 2 }, "quantile_predictions",
    "float32")
  local output = tfa.metrics.quantile_loss(graph, labels, predictions, 0.5,
    { name = "quantile_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quantile loss")
  assert_true(tfa.metrics.QuantileLoss == tfa.metrics.quantile_loss)
end)

test("mean_pinball_loss averages quantiles", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "pinball_labels", "float32")
  local prediction = tf.constant(graph, { 0, 1, 2 }, "pinball_prediction",
    "float32")
  local output = tfa.metrics.mean_pinball_loss(graph, labels,
    { prediction, prediction }, { 0.1, 0.9 }, { name = "pinball" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "mean pinball")
  assert_true(tfa.metrics.MeanPinballLoss == tfa.metrics.mean_pinball_loss)
end)

test("crps doubles mean pinball", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "crps_labels", "float32")
  local prediction = tf.constant(graph, { 0, 1, 2 }, "crps_prediction",
    "float32")
  local output = tfa.metrics.crps(graph, labels, { prediction, prediction },
    { 0.1, 0.9 }, { name = "crps" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "CRPS")
  assert_true(tfa.metrics.CRPS == tfa.metrics.crps)
end)

test("weighted_interval_score matches interval score", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "wis_labels", "float32")
  local lower = tf.constant(graph, { 0, 1, 2 }, "wis_lower", "float32")
  local upper = tf.constant(graph, { 0, 1, 2 }, "wis_upper", "float32")
  local output = tfa.metrics.weighted_interval_score(graph, labels, lower,
    upper, { alpha = 0.1, name = "wis" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "weighted interval score")
  assert_true(tfa.metrics.WeightedIntervalScore ==
    tfa.metrics.weighted_interval_score)
end)

test("quantile_calibration_error compares coverage", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1, 2 }, "qcal_labels", "float32")
  local prediction = tf.constant(graph, { 0, 1, 2 }, "qcal_prediction",
    "float32")
  local output = tfa.metrics.quantile_calibration_error(graph, labels,
    { prediction, prediction }, { 0.1, 0.9 }, { name = "qcal" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "quantile calibration error")
  assert_true(tfa.metrics.QuantileCalibrationError ==
    tfa.metrics.quantile_calibration_error)
end)

test("demographic_parity_difference compares positive rates", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "dp_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "dp_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "dp_groups", "int32")
  local output = tfa.metrics.demographic_parity_difference(graph, labels,
    predictions, groups, { name = "dp" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "demographic parity")
  assert_true(tfa.metrics.DemographicParityDifference ==
    tfa.metrics.demographic_parity_difference)
end)

test("equal_opportunity_difference compares TPR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "eo_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "eo_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "eo_groups", "int32")
  local output = tfa.metrics.equal_opportunity_difference(graph, labels,
    predictions, groups, { name = "eo" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "equal opportunity")
  assert_true(tfa.metrics.EqualOpportunityDifference ==
    tfa.metrics.equal_opportunity_difference)
end)

test("equalized_odds_difference compares TPR and FPR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "eod_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "eod_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "eod_groups",
    "int32")
  local output = tfa.metrics.equalized_odds_difference(graph, labels,
    predictions, groups, { name = "eod" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "equalized odds")
  assert_true(tfa.metrics.EqualizedOddsDifference ==
    tfa.metrics.equalized_odds_difference)
end)

test("predictive_parity_difference compares PPV", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "ppv_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "ppv_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "ppv_groups",
    "int32")
  local output = tfa.metrics.predictive_parity_difference(graph, labels,
    predictions, groups, { name = "ppv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "predictive parity")
  assert_true(tfa.metrics.PredictiveParityDifference ==
    tfa.metrics.predictive_parity_difference)
end)

test("disparate_impact_ratio compares positive rates", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "di_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "di_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "di_groups", "int32")
  local output = tfa.metrics.disparate_impact_ratio(graph, labels, predictions,
    groups, { name = "di" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "disparate impact")
  assert_true(tfa.metrics.DisparateImpactRatio ==
    tfa.metrics.disparate_impact_ratio)
end)

test("accuracy_parity_difference compares group accuracy", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "ap_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "ap_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "ap_groups", "int32")
  local output = tfa.metrics.accuracy_parity_difference(graph, labels,
    predictions, groups, { name = "accuracy_parity" })
  local value = run(graph, {}, output)
  near(value, 1 / 3, 1e-6, "accuracy parity")
  assert_true(tfa.metrics.AccuracyParityDifference ==
    tfa.metrics.accuracy_parity_difference)
end)

test("false_positive_rate_difference compares FPR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "fpr_g_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "fpr_g_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "fpr_g_groups",
    "int32")
  local output = tfa.metrics.false_positive_rate_difference(graph, labels,
    predictions, groups, { name = "fpr_difference" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "FPR difference")
  assert_true(tfa.metrics.FalsePositiveRateDifference ==
    tfa.metrics.false_positive_rate_difference)
end)

test("false_negative_rate_difference compares FNR", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "fnr_g_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "fnr_g_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "fnr_g_groups",
    "int32")
  local output = tfa.metrics.false_negative_rate_difference(graph, labels,
    predictions, groups, { name = "fnr_difference" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "FNR difference")
  assert_true(tfa.metrics.FalseNegativeRateDifference ==
    tfa.metrics.false_negative_rate_difference)
end)

test("treatment_equality compares error ratios", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "treatment_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "treatment_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "treatment_groups",
    "int32")
  local output = tfa.metrics.treatment_equality(graph, labels, predictions,
    groups, { name = "treatment_equality" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "treatment equality")
  assert_true(tfa.metrics.TreatmentEquality == tfa.metrics.treatment_equality)
end)

test("negative_predictive_value_difference compares NPV", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 1, 0, 1, 0, 0 }, "npv_g_labels",
    "float32")
  local predictions = tf.constant(graph, { 1, 1, 0, 0, 0, 0 },
    "npv_g_predictions", "float32")
  local groups = tf.constant(graph, { 0, 0, 0, 1, 1, 1 }, "npv_g_groups",
    "int32")
  local output = tfa.metrics.negative_predictive_value_difference(graph,
    labels, predictions, groups, { name = "npv_difference" })
  local value = run(graph, {}, output)
  near(value, 1 / 3, 1e-6, "NPV difference")
  assert_true(tfa.metrics.NegativePredictiveValueDifference ==
    tfa.metrics.negative_predictive_value_difference)
end)

test("balanced_softmax adjusts by priors", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "balanced_sm_labels", "int32")
  local logits = tf.constant(graph, { { 10, 0 }, { 0, 10 } },
    "balanced_sm_logits", "float32")
  local output = tfa.losses.balanced_softmax(graph, labels, logits,
    { input_shape = { 2, 2 }, priors = { 0.5, 0.5 }, name = "balanced_sm" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "balanced softmax")
  assert_true(tfa.losses.BalancedSoftmax == tfa.losses.balanced_softmax)
end)

test("class_balanced_focal weights focal loss", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "balanced_focal_labels",
    "int32")
  local logits = tf.constant(graph, { { 10, 0 }, { 0, 10 } },
    "balanced_focal_logits", "float32")
  local output = tfa.losses.class_balanced_focal(graph, labels, logits,
    { input_shape = { 2, 2 }, weights = { 1, 1 }, name = "balanced_focal" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "class-balanced focal")
  assert_true(tfa.losses.ClassBalancedFocal ==
    tfa.losses.class_balanced_focal)
end)

test("weighted_binary_crossentropy weights positives", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "weighted_bce_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "weighted_bce_predictions", "float32")
  local output = tfa.losses.weighted_binary_crossentropy(graph, labels,
    predictions, { positive_weight = 2, name = "weighted_bce" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-6, "weighted BCE")
  assert_true(tfa.losses.WeightedBinaryCrossentropy ==
    tfa.losses.weighted_binary_crossentropy)
end)

test("weighted_categorical_crossentropy weights classes", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "weighted_ce_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "weighted_ce_predictions", "float32")
  local output = tfa.losses.weighted_categorical_crossentropy(graph, labels,
    predictions, { weights = { 1, 2 }, name = "weighted_ce" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "weighted categorical CE")
  assert_true(tfa.losses.WeightedCategoricalCrossentropy ==
    tfa.losses.weighted_categorical_crossentropy)
end)

test("weighted_sparse_categorical_crossentropy weights ids", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 0, 1 }, "weighted_sparse_labels",
    "int32")
  local logits = tf.constant(graph, { { 10, 0 }, { 0, 10 } },
    "weighted_sparse_logits", "float32")
  local output = tfa.losses.weighted_sparse_categorical_crossentropy(graph,
    labels, logits, { input_shape = { 2, 2 }, weights = { 1, 2 },
      name = "weighted_sparse" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "weighted sparse categorical CE")
  assert_true(tfa.losses.WeightedSparseCategoricalCrossentropy ==
    tfa.losses.weighted_sparse_categorical_crossentropy)
end)

test("symmetric_crossentropy is small for correct labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "sce_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "sce_predictions", "float32")
  local output = tfa.losses.symmetric_crossentropy(graph, labels, predictions,
    { name = "sce" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "symmetric crossentropy")
  assert_true(tfa.losses.SymmetricCrossentropy ==
    tfa.losses.symmetric_crossentropy)
end)

test("generalized_crossentropy is zero for correct labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "gce_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "gce_predictions", "float32")
  local output = tfa.losses.generalized_crossentropy(graph, labels, predictions,
    { name = "gce" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "generalized crossentropy")
  assert_true(tfa.losses.GeneralizedCrossentropy ==
    tfa.losses.generalized_crossentropy)
end)

test("taylor_crossentropy is zero for correct labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "taylor_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "taylor_predictions", "float32")
  local output = tfa.losses.taylor_crossentropy(graph, labels, predictions,
    { name = "taylor" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Taylor crossentropy")
  assert_true(tfa.losses.TaylorCrossentropy ==
    tfa.losses.taylor_crossentropy)
end)

test("normalized_crossentropy is zero for correct labels", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "nce_labels",
    "float32")
  local predictions = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "nce_predictions", "float32")
  local output = tfa.losses.normalized_crossentropy(graph, labels, predictions,
    { name = "nce" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normalized crossentropy")
  assert_true(tfa.losses.NormalizedCrossentropy ==
    tfa.losses.normalized_crossentropy)
end)

test("bi_tempered is small for confident logits", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "bi_labels",
    "float32")
  local logits = tf.constant(graph, { { 10, 0 }, { 0, 10 } }, "bi_logits",
    "float32")
  local output = tfa.losses.bi_tempered(graph, labels, logits,
    { name = "bi_tempered" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "bi-tempered")
  assert_true(tfa.losses.BiTempered == tfa.losses.bi_tempered)
end)

test("keypoint_distance averages visible points", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kp_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kp_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kp_visibility",
    "bool")
  local output = tfa.metrics.keypoint_distance(graph, labels, predictions,
    visibility, { name = "kp_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint distance")
  assert_true(tfa.metrics.KeypointDistance == tfa.metrics.keypoint_distance)
end)

test("keypoint_accuracy counts points within threshold", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kpa_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kpa_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kpa_visibility",
    "bool")
  local output = tfa.metrics.keypoint_accuracy(graph, labels, predictions,
    visibility, 0.1, { name = "kp_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "keypoint accuracy")
  assert_true(tfa.metrics.KeypointAccuracy == tfa.metrics.keypoint_accuracy)
end)

test("pck normalizes distance by scale", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "pck_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "pck_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "pck_visibility",
    "bool")
  local output = tfa.metrics.pck(graph, labels, predictions, visibility, 0.1,
    { scale = 1, name = "pck" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "PCK")
  assert_true(tfa.metrics.PCK == tfa.metrics.pck)
end)

test("visible_keypoint_ratio measures visibility", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "visible_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "visible_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "visible_mask",
    "bool")
  local output = tfa.metrics.visible_keypoint_ratio(graph, labels, predictions,
    visibility, { name = "visible_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "visible keypoint ratio")
  assert_true(tfa.metrics.VisibleKeypointRatio ==
    tfa.metrics.visible_keypoint_ratio)
end)

test("keypoint_recall_at_threshold averages per keypoint", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kpr_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kpr_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kpr_visibility",
    "bool")
  local output = tfa.metrics.keypoint_recall_at_threshold(graph, labels,
    predictions, visibility, 0.1, { name = "kp_recall" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "keypoint recall")
  assert_true(tfa.metrics.KeypointRecallAtThreshold ==
    tfa.metrics.keypoint_recall_at_threshold)
end)

test("nme normalizes keypoint error", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "nme_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "nme_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "nme_visibility",
    "bool")
  local output = tfa.metrics.nme(graph, labels, predictions, visibility,
    { scale = 1, name = "nme" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "NME")
  assert_true(tfa.metrics.NME == tfa.metrics.nme)
end)

test("keypoint_failure_rate is zero for correct points", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "fail_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "fail_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "fail_visibility",
    "bool")
  local output = tfa.metrics.keypoint_failure_rate(graph, labels, predictions,
    visibility, 0.1, { name = "failure_rate" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint failure rate")
  assert_true(tfa.metrics.KeypointFailureRate ==
    tfa.metrics.keypoint_failure_rate)
end)

test("per_keypoint_error returns one value per keypoint", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "per_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "per_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "per_visibility",
    "bool")
  local output = tfa.metrics.per_keypoint_error(graph, labels, predictions,
    visibility, { name = "per_keypoint" })
  local values = run(graph, {}, output)
  near(values[1], 0, 1e-6, "per-keypoint first")
  near(values[2], 0, 1e-6, "per-keypoint second")
  assert_true(tfa.metrics.PerKeypointError ==
    tfa.metrics.per_keypoint_error)
end)

test("oks is one for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "oks_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "oks_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "oks_visibility",
    "bool")
  local output = tfa.metrics.oks(graph, labels, predictions, visibility,
    { scale = 1, name = "oks" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "OKS")
  assert_true(tfa.metrics.OKS == tfa.metrics.oks)
end)

test("visible_keypoint_count counts visible points", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "count_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "count_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "count_visibility",
    "bool")
  local output = tfa.metrics.visible_keypoint_count(graph, labels, predictions,
    visibility, { name = "visible_count" })
  local value = run(graph, {}, output)
  near(value, 2, 0, "visible keypoint count")
  assert_true(tfa.metrics.VisibleKeypointCount ==
    tfa.metrics.visible_keypoint_count)
end)

test("keypoint_l1 is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kpl1_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kpl1_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kpl1_visibility",
    "bool")
  local output = tfa.losses.keypoint_l1(graph, labels, predictions, visibility,
    { name = "keypoint_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint L1")
  assert_true(tfa.losses.KeypointL1 == tfa.losses.keypoint_l1)
end)

test("keypoint_l2 is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kpl2_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kpl2_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kpl2_visibility",
    "bool")
  local output = tfa.losses.keypoint_l2(graph, labels, predictions, visibility,
    { name = "keypoint_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint L2")
  assert_true(tfa.losses.KeypointL2 == tfa.losses.keypoint_l2)
end)

test("keypoint_distance_loss is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "kpd_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "kpd_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "kpd_visibility",
    "bool")
  local output = tfa.losses.keypoint_distance_loss(graph, labels, predictions,
    visibility, { name = "keypoint_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint distance loss")
  assert_true(tfa.losses.KeypointDistanceLoss ==
    tfa.losses.keypoint_distance_loss)
end)

test("wing_loss is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "wing_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "wing_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "wing_visibility",
    "bool")
  local output = tfa.losses.wing_loss(graph, labels, predictions, visibility,
    { name = "wing" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "wing loss")
  assert_true(tfa.losses.WingLoss == tfa.losses.wing_loss)
end)

test("oks_loss is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "oksl_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "oksl_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "oksl_visibility",
    "bool")
  local output = tfa.losses.oks_loss(graph, labels, predictions, visibility,
    { scale = 1, name = "oks_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "OKS loss")
  assert_true(tfa.losses.OKSLoss == tfa.losses.oks_loss)
end)

test("keypoint_huber is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "huber_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "huber_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "huber_visibility",
    "bool")
  local output = tfa.losses.keypoint_huber(graph, labels, predictions,
    visibility, { name = "keypoint_huber" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint Huber")
  assert_true(tfa.losses.KeypointHuber == tfa.losses.keypoint_huber)
end)

test("keypoint_log_cosh is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "logcosh_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "logcosh_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } },
    "logcosh_visibility", "bool")
  local output = tfa.losses.keypoint_log_cosh(graph, labels, predictions,
    visibility, { name = "keypoint_log_cosh" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint log-cosh")
  assert_true(tfa.losses.KeypointLogCosh == tfa.losses.keypoint_log_cosh)
end)

test("keypoint_pseudo_huber is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "pseudo_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "pseudo_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } },
    "pseudo_visibility", "bool")
  local output = tfa.losses.keypoint_pseudo_huber(graph, labels, predictions,
    visibility, { name = "keypoint_pseudo_huber" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint pseudo-Huber")
  assert_true(tfa.losses.KeypointPseudoHuber ==
    tfa.losses.keypoint_pseudo_huber)
end)

test("keypoint_charbonnier is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "charbonnier_labels", "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "charbonnier_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } },
    "charbonnier_visibility", "bool")
  local output = tfa.losses.keypoint_charbonnier(graph, labels, predictions,
    visibility, { name = "keypoint_charbonnier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint Charbonnier")
  assert_true(tfa.losses.KeypointCharbonnier ==
    tfa.losses.keypoint_charbonnier)
end)

test("keypoint_geman_mcclure is zero for perfect keypoints", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } }, "geman_labels",
    "float32")
  local predictions = tf.constant(graph, { { { 0, 0 }, { 1, 1 } } },
    "geman_predictions", "float32")
  local visibility = tf.constant(graph, { { true, true } }, "geman_visibility",
    "bool")
  local output = tfa.losses.keypoint_geman_mcclure(graph, labels, predictions,
    visibility, { name = "keypoint_geman_mcclure" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "keypoint Geman-McClure")
  assert_true(tfa.losses.KeypointGemanMcClure ==
    tfa.losses.keypoint_geman_mcclure)
end)

test("gram_matrix normalizes feature products", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "gram_features",
    "float32")
  local output = tfa.losses.gram_matrix(graph, features,
    { input_shape = { 2, 2 }, name = "gram" })
  local value = run(graph, {}, output)
  near(value[1][1], 0.5, 1e-6, "gram diagonal")
  near(value[1][2], 0, 1e-6, "gram off diagonal")
  assert_true(tfa.losses.GramMatrix == tfa.losses.gram_matrix)
end)

test("content_loss is zero for equal features", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "content_features",
    "float32")
  local output = tfa.losses.content_loss(graph, features, features,
    { name = "content" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "content loss")
  assert_true(tfa.losses.ContentLoss == tfa.losses.content_loss)
end)

test("style_loss is zero for equal features", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "style_features",
    "float32")
  local output = tfa.losses.style_loss(graph, features, features,
    { input_shape = { 2, 2 }, name = "style" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "style loss")
  assert_true(tfa.losses.StyleLoss == tfa.losses.style_loss)
end)

test("style_transfer_loss combines content and style", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "transfer_features",
    "float32")
  local output = tfa.losses.style_transfer_loss(graph, features, features,
    { input_shape = { 2, 2 }, style_weight = 2, name = "transfer" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "style transfer loss")
  assert_true(tfa.losses.StyleTransferLoss == tfa.losses.style_transfer_loss)
end)

test("color_loss is zero for equal channel means", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "color_features",
    "float32")
  local output = tfa.losses.color_loss(graph, features, features,
    { name = "color" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "color loss")
  assert_true(tfa.losses.ColorLoss == tfa.losses.color_loss)
end)

test("adversarial_loss is small for correct logits", function()
  local graph = tf.Graph.new()
  local labels = tf.constant(graph, { 1, 0 }, "adv_labels", "float32")
  local logits = tf.constant(graph, { 10, -10 }, "adv_logits", "float32")
  local output = tfa.losses.adversarial_loss(graph, labels, logits,
    { name = "adversarial" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "adversarial loss")
  assert_true(tfa.losses.AdversarialLoss == tfa.losses.adversarial_loss)
end)

test("generator_loss is small for confident fakes", function()
  local graph = tf.Graph.new()
  local logits = tf.constant(graph, { 10, 10 }, "generator_logits", "float32")
  local output = tfa.losses.generator_loss(graph, logits,
    { name = "generator" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "generator loss")
  assert_true(tfa.losses.GeneratorLoss == tfa.losses.generator_loss)
end)

test("discriminator_loss is small for separated logits", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 10, 10 }, "disc_real", "float32")
  local fake = tf.constant(graph, { -10, -10 }, "disc_fake", "float32")
  local output = tfa.losses.discriminator_loss(graph, real, fake,
    { name = "discriminator" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "discriminator loss")
  assert_true(tfa.losses.DiscriminatorLoss == tfa.losses.discriminator_loss)
end)

test("wasserstein_loss measures critic gap", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 2, 2 }, "wasserstein_real", "float32")
  local fake = tf.constant(graph, { 0, 0 }, "wasserstein_fake", "float32")
  local output = tfa.losses.wasserstein_loss(graph, real, fake,
    { name = "wasserstein" })
  local value = run(graph, {}, output)
  near(value, -2, 1e-6, "Wasserstein loss")
  assert_true(tfa.losses.WassersteinLoss == tfa.losses.wasserstein_loss)
end)

test("hinge_loss penalizes incorrect margins", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 2, 2 }, "hinge_real", "float32")
  local fake = tf.constant(graph, { 0, 0 }, "hinge_fake", "float32")
  local output = tfa.losses.hinge_gan_loss(graph, real, fake, { name = "hinge" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "hinge loss")
  assert_true(tfa.losses.HingeGANLoss == tfa.losses.hinge_gan_loss)
end)

test("least_squares_generator_loss penalizes low fake scores", function()
  local graph = tf.Graph.new()
  local fake = tf.constant(graph, { -1, -1 }, "lsg_fake", "float32")
  local output = tfa.losses.least_squares_generator_loss(graph, fake,
    { name = "lsg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "LSGAN generator")
  assert_true(tfa.losses.LeastSquaresGeneratorLoss ==
    tfa.losses.least_squares_generator_loss)
end)

test("least_squares_discriminator_loss separates real and fake", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 1 }, "lsd_real", "float32")
  local fake = tf.constant(graph, { -1, -1 }, "lsd_fake", "float32")
  local output = tfa.losses.least_squares_discriminator_loss(graph, real,
    fake, { name = "lsd" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "LSGAN discriminator")
  assert_true(tfa.losses.LeastSquaresDiscriminatorLoss ==
    tfa.losses.least_squares_discriminator_loss)
end)

test("relativistic_generator_loss uses relative scores", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 1 }, "rg_real", "float32")
  local fake = tf.constant(graph, { -1, -1 }, "rg_fake", "float32")
  local output = tfa.losses.relativistic_generator_loss(graph, real, fake,
    { name = "rg" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "RaLSGAN generator")
  assert_true(tfa.losses.RelativisticGeneratorLoss ==
    tfa.losses.relativistic_generator_loss)
end)

test("relativistic_discriminator_loss uses relative scores", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 1 }, "rd_real", "float32")
  local fake = tf.constant(graph, { -1, -1 }, "rd_fake", "float32")
  local output = tfa.losses.relativistic_discriminator_loss(graph, real, fake,
    { name = "rd" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "RaLSGAN discriminator")
  assert_true(tfa.losses.RelativisticDiscriminatorLoss ==
    tfa.losses.relativistic_discriminator_loss)
end)

test("boundary_equilibrium_loss measures score gap", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 1 }, "be_real", "float32")
  local fake = tf.constant(graph, { -1, -1 }, "be_fake", "float32")
  local output = tfa.losses.boundary_equilibrium_loss(graph, real, fake,
    { name = "be" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "BEGAN loss")
  assert_true(tfa.losses.BoundaryEquilibriumLoss ==
    tfa.losses.boundary_equilibrium_loss)
end)

test("feature_matching_loss is zero for equal features", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 1 }, { 2, 2 } }, "fm_features",
    "float32")
  local output = tfa.losses.feature_matching_loss(graph, features, features,
    { name = "feature_matching" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "feature matching")
  assert_true(tfa.losses.FeatureMatchingLoss ==
    tfa.losses.feature_matching_loss)
end)

test("dragan_loss is small for separated logits", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 10, 10 }, "dragan_real", "float32")
  local fake = tf.constant(graph, { -10, -10 }, "dragan_fake", "float32")
  local output = tfa.losses.dragan_loss(graph, real, fake,
    { name = "dragan" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "DRAGAN loss")
  assert_true(tfa.losses.DRAGANLoss == tfa.losses.dragan_loss)
end)

test("wasserstein_generator_loss rewards high fake scores", function()
  local graph = tf.Graph.new()
  local fake = tf.constant(graph, { -1, -1 }, "wgen_fake", "float32")
  local output = tfa.losses.wasserstein_generator_loss(graph, fake,
    { name = "wgan_generator" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "WGAN generator")
  assert_true(tfa.losses.WassersteinGeneratorLoss ==
    tfa.losses.wasserstein_generator_loss)
end)

test("wasserstein_discriminator_loss measures critic gap", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 1 }, "wdis_real", "float32")
  local fake = tf.constant(graph, { -1, -1 }, "wdis_fake", "float32")
  local output = tfa.losses.wasserstein_discriminator_loss(graph, real, fake,
    { name = "wgan_discriminator" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "WGAN discriminator")
  assert_true(tfa.losses.WassersteinDiscriminatorLoss ==
    tfa.losses.wasserstein_discriminator_loss)
end)

test("non_saturating_generator_loss is small for confident fakes", function()
  local graph = tf.Graph.new()
  local fake = tf.constant(graph, { 10, 10 }, "nonsat_fake", "float32")
  local output = tfa.losses.non_saturating_generator_loss(graph, fake,
    { name = "non_saturating" })
  local value = run(graph, {}, output)
  assert_true(value < 1e-4, "non-saturating generator")
  assert_true(tfa.losses.NonSaturatingGeneratorLoss ==
    tfa.losses.non_saturating_generator_loss)
end)

test("cycle_consistency_loss is zero for reconstructions", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 1, 2 }, { 3, 4 } } }, "cycle_image",
    "float32")
  local output = tfa.losses.cycle_consistency_loss(graph, image, image,
    { name = "cycle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "cycle consistency")
  assert_true(tfa.losses.CycleConsistencyLoss ==
    tfa.losses.cycle_consistency_loss)
end)

test("identity_loss is zero for identical images", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 1, 2 }, { 3, 4 } } }, "identity_image",
    "float32")
  local output = tfa.losses.identity_loss(graph, image, image,
    { name = "identity" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "identity loss")
  assert_true(tfa.losses.IdentityLoss == tfa.losses.identity_loss)
end)

test("perceptual_loss is zero for equal features", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "perceptual_features", "float32")
  local output = tfa.losses.perceptual_loss(graph, features, features,
    { name = "perceptual" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "perceptual loss")
  assert_true(tfa.losses.PerceptualLoss == tfa.losses.perceptual_loss)
end)

test("feature_consistency_loss is zero for equal features", function()
  local graph = tf.Graph.new()
  local features = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "consistency_features", "float32")
  local output = tfa.losses.feature_consistency_loss(graph, features, features,
    { name = "feature_consistency" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "feature consistency")
  assert_true(tfa.losses.FeatureConsistencyLoss ==
    tfa.losses.feature_consistency_loss)
end)

test("cycle_gan_loss combines cycle and identity terms", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 1, 2 }, { 3, 4 } } }, "cyclegan_image",
    "float32")
  local output = tfa.losses.cycle_gan_loss(graph, image, image, image, image,
    { cycle_weight = 10, identity_weight = 5, name = "cyclegan" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "CycleGAN")
  assert_true(tfa.losses.CycleGANLoss == tfa.losses.cycle_gan_loss)
end)

test("depth_l1 is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "depth_l1_input",
    "float32")
  local output = tfa.losses.depth_l1(graph, depth, depth, { name = "depth_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "depth L1")
  assert_true(tfa.losses.DepthL1 == tfa.losses.depth_l1)
end)

test("depth_l2 is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "depth_l2_input",
    "float32")
  local output = tfa.losses.depth_l2(graph, depth, depth, { name = "depth_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "depth L2")
  assert_true(tfa.losses.DepthL2 == tfa.losses.depth_l2)
end)

test("berhu is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "berhu_input",
    "float32")
  local output = tfa.losses.berhu(graph, depth, depth, { name = "berhu" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "BerHu")
  assert_true(tfa.losses.BerHu == tfa.losses.berhu)
end)

test("silog is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "silog_input",
    "float32")
  local output = tfa.losses.silog(graph, depth, depth, { name = "silog" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "SILog")
  assert_true(tfa.losses.SILog == tfa.losses.silog)
end)

test("scale_invariant_loss is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } },
    "scale_invariant_input", "float32")
  local output = tfa.losses.scale_invariant_loss(graph, depth, depth,
    { name = "scale_invariant" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "scale-invariant loss")
  assert_true(tfa.losses.ScaleInvariantLoss ==
    tfa.losses.scale_invariant_loss)
end)

test("abs_relative_error is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "abs_rel_depth",
    "float32")
  local output = tfa.metrics.abs_relative_error(graph, depth, depth,
    { name = "abs_relative" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "absolute relative error")
  assert_true(tfa.metrics.AbsRelativeError == tfa.metrics.abs_relative_error)
end)

test("squared_relative_error is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "sq_rel_depth",
    "float32")
  local output = tfa.metrics.squared_relative_error(graph, depth, depth,
    { name = "squared_relative" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "squared relative error")
  assert_true(tfa.metrics.SquaredRelativeError ==
    tfa.metrics.squared_relative_error)
end)

test("depth_rmse is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "rmse_depth",
    "float32")
  local output = tfa.metrics.depth_rmse(graph, depth, depth,
    { name = "depth_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "depth RMSE")
  assert_true(tfa.metrics.DepthRMSE == tfa.metrics.depth_rmse)
end)

test("depth_log_rmse is zero for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "log_rmse_depth",
    "float32")
  local output = tfa.metrics.depth_log_rmse(graph, depth, depth,
    { name = "depth_log_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "depth log RMSE")
  assert_true(tfa.metrics.DepthLogRMSE == tfa.metrics.depth_log_rmse)
end)

test("depth_accuracy is one for equal depths", function()
  local graph = tf.Graph.new()
  local depth = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "accuracy_depth",
    "float32")
  local output = tfa.metrics.depth_accuracy(graph, depth, depth,
    { threshold = 1.25, name = "depth_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "depth accuracy")
  assert_true(tfa.metrics.DepthAccuracy == tfa.metrics.depth_accuracy)
end)

test("endpoint_error is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "endpoint_flow",
    "float32")
  local output = tfa.metrics.endpoint_error(graph, flow, flow,
    { name = "endpoint" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "endpoint error")
  assert_true(tfa.metrics.EndpointError == tfa.metrics.endpoint_error)
end)

test("angular_error is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "angular_flow",
    "float32")
  local output = tfa.metrics.angular_error(graph, flow, flow,
    { name = "angular" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "angular error")
  assert_true(tfa.metrics.AngularError == tfa.metrics.angular_error)
end)

test("flow_magnitude_error is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "magnitude_flow",
    "float32")
  local output = tfa.metrics.flow_magnitude_error(graph, flow, flow,
    { name = "magnitude" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "flow magnitude error")
  assert_true(tfa.metrics.FlowMagnitudeError ==
    tfa.metrics.flow_magnitude_error)
end)

test("flow_outlier_rate is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "outlier_flow",
    "float32")
  local output = tfa.metrics.flow_outlier_rate(graph, flow, flow, 0.1,
    { name = "outlier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "flow outlier rate")
  assert_true(tfa.metrics.FlowOutlierRate == tfa.metrics.flow_outlier_rate)
end)

test("flow_accuracy is one for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "flow_accuracy_input",
    "float32")
  local output = tfa.metrics.flow_accuracy(graph, flow, flow, 0.1,
    { name = "flow_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "flow accuracy")
  assert_true(tfa.metrics.FlowAccuracy == tfa.metrics.flow_accuracy)
end)

test("flow_l1 is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "flow_l1_input",
    "float32")
  local output = tfa.losses.flow_l1(graph, flow, flow, { name = "flow_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "flow L1")
  assert_true(tfa.losses.FlowL1 == tfa.losses.flow_l1)
end)

test("flow_l2 is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "flow_l2_input",
    "float32")
  local output = tfa.losses.flow_l2(graph, flow, flow, { name = "flow_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "flow L2")
  assert_true(tfa.losses.FlowL2 == tfa.losses.flow_l2)
end)

test("endpoint_loss is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "endpoint_loss_input",
    "float32")
  local output = tfa.losses.endpoint_loss(graph, flow, flow,
    { name = "endpoint_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "endpoint loss")
  assert_true(tfa.losses.EndpointLoss == tfa.losses.endpoint_loss)
end)

test("angular_loss is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "angular_loss_input",
    "float32")
  local output = tfa.losses.angular_loss(graph, flow, flow,
    { name = "angular_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "angular loss")
  assert_true(tfa.losses.AngularLoss == tfa.losses.angular_loss)
end)

test("flow_magnitude_loss is zero for equal flow", function()
  local graph = tf.Graph.new()
  local flow = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "magnitude_loss_input",
    "float32")
  local output = tfa.losses.flow_magnitude_loss(graph, flow, flow,
    { name = "magnitude_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "flow magnitude loss")
  assert_true(tfa.losses.FlowMagnitudeLoss == tfa.losses.flow_magnitude_loss)
end)

test("chamfer_distance is zero for equal point clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "chamfer_points", "float32")
  local output = tfa.losses.chamfer_distance(graph, points, points,
    { name = "chamfer" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Chamfer distance")
  assert_true(tfa.losses.ChamferDistance == tfa.losses.chamfer_distance)
end)

test("nearest_neighbor_distance is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "neighbor_points", "float32")
  local output = tfa.losses.nearest_neighbor_distance(graph, points, points,
    { name = "nearest_neighbor" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "nearest-neighbor distance")
  assert_true(tfa.losses.NearestNeighborDistance ==
    tfa.losses.nearest_neighbor_distance)
end)

test("earth_mover_distance is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "mover_points", "float32")
  local output = tfa.losses.earth_mover_distance(graph, points, points,
    { name = "earth_mover" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "earth mover distance")
  assert_true(tfa.losses.EarthMoverDistance ==
    tfa.losses.earth_mover_distance)
end)

test("pointcloud_l1 is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "pointcloud_l1_points", "float32")
  local output = tfa.losses.pointcloud_l1(graph, points, points,
    { name = "pointcloud_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point-cloud L1")
  assert_true(tfa.losses.PointCloudL1 == tfa.losses.pointcloud_l1)
end)

test("pointcloud_l2 is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "pointcloud_l2_points", "float32")
  local output = tfa.losses.pointcloud_l2(graph, points, points,
    { name = "pointcloud_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point-cloud L2")
  assert_true(tfa.losses.PointCloudL2 == tfa.losses.pointcloud_l2)
end)

test("chamfer_distance metric is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "chamfer_metric_points", "float32")
  local output = tfa.metrics.chamfer_distance(graph, points, points,
    { name = "chamfer_metric" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "Chamfer metric")
  assert_true(tfa.metrics.ChamferDistance == tfa.metrics.chamfer_distance)
end)

test("nearest_neighbor_accuracy is one for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "neighbor_accuracy_points", "float32")
  local output = tfa.metrics.nearest_neighbor_accuracy(graph, points, points,
    0.1, { name = "neighbor_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "nearest-neighbor accuracy")
  assert_true(tfa.metrics.NearestNeighborAccuracy ==
    tfa.metrics.nearest_neighbor_accuracy)
end)

test("pointcloud_rmse is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "pointcloud_rmse_points", "float32")
  local output = tfa.metrics.pointcloud_rmse(graph, points, points,
    { name = "pointcloud_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point-cloud RMSE")
  assert_true(tfa.metrics.PointCloudRMSE == tfa.metrics.pointcloud_rmse)
end)

test("pointcloud_mae is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "pointcloud_mae_points", "float32")
  local output = tfa.metrics.pointcloud_mae(graph, points, points,
    { name = "pointcloud_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point-cloud MAE")
  assert_true(tfa.metrics.PointCloudMAE == tfa.metrics.pointcloud_mae)
end)

test("pointcloud_outlier_rate is zero for equal clouds", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 1, 1 } },
    "pointcloud_outlier_points", "float32")
  local output = tfa.metrics.pointcloud_outlier_rate(graph, points, points,
    0.1, { name = "pointcloud_outlier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point-cloud outlier rate")
  assert_true(tfa.metrics.PointCloudOutlierRate ==
    tfa.metrics.pointcloud_outlier_rate)
end)

test("translation_error is zero for equal translations", function()
  local graph = tf.Graph.new()
  local translation = tf.constant(graph, { 0, 0, 0 }, "te_translation",
    "float32")
  local output = tfa.metrics.translation_error(graph, translation, translation,
    { name = "translation_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "translation error")
  assert_true(tfa.metrics.TranslationError == tfa.metrics.translation_error)
end)

test("rotation_error is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "re_rotation", "float32")
  local output = tfa.metrics.rotation_error(graph, rotation, rotation,
    { name = "rotation_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation error")
  assert_true(tfa.metrics.RotationError == tfa.metrics.rotation_error)
end)

test("pose_error combines translation and rotation", function()
  local graph = tf.Graph.new()
  local translation = tf.constant(graph, { 0, 0, 0 }, "pe_translation",
    "float32")
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "pe_rotation", "float32")
  local output = tfa.metrics.pose_error(graph, translation, translation,
    rotation, rotation, { name = "pose_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "pose error")
  assert_true(tfa.metrics.PoseError == tfa.metrics.pose_error)
end)

test("scale_error is zero for equal scales", function()
  local graph = tf.Graph.new()
  local scale = tf.constant(graph, { 1, 1, 1 }, "scale_value", "float32")
  local output = tfa.metrics.scale_error(graph, scale, scale,
    { name = "scale_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "scale error")
  assert_true(tfa.metrics.ScaleError == tfa.metrics.scale_error)
end)

test("registration_accuracy is one for equal poses", function()
  local graph = tf.Graph.new()
  local translations = tf.constant(graph, { { 0, 0, 0 } },
    "registration_translations", "float32")
  local output = tfa.metrics.registration_accuracy(graph, translations,
    translations, 0.1, { name = "registration_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "registration accuracy")
  assert_true(tfa.metrics.RegistrationAccuracy ==
    tfa.metrics.registration_accuracy)
end)

test("translation_loss is zero for equal translations", function()
  local graph = tf.Graph.new()
  local translation = tf.constant(graph, { 0, 0, 0 }, "tl_target", "float32")
  local output = tfa.losses.translation_loss(graph, translation, translation,
    { name = "translation_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "translation loss")
  assert_true(tfa.losses.TranslationLoss == tfa.losses.translation_loss)
end)

test("rotation_loss is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "rl_target", "float32")
  local output = tfa.losses.rotation_loss(graph, rotation, rotation,
    { name = "rotation_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation loss")
  assert_true(tfa.losses.RotationLoss == tfa.losses.rotation_loss)
end)

test("scale_loss is zero for equal scales", function()
  local graph = tf.Graph.new()
  local scale = tf.constant(graph, { 1, 1, 1 }, "sl_target", "float32")
  local output = tfa.losses.scale_loss(graph, scale, scale,
    { name = "scale_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "scale loss")
  assert_true(tfa.losses.ScaleLoss == tfa.losses.scale_loss)
end)

test("pose_loss combines translation and rotation", function()
  local graph = tf.Graph.new()
  local translation = tf.constant(graph, { 0, 0, 0 }, "pl_translation",
    "float32")
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "pl_rotation", "float32")
  local output = tfa.losses.pose_loss(graph, translation, translation,
    rotation, rotation, { name = "pose_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "pose loss")
  assert_true(tfa.losses.PoseLoss == tfa.losses.pose_loss)
end)

test("registration_loss combines pose and scale", function()
  local graph = tf.Graph.new()
  local translation = tf.constant(graph, { 0, 0, 0 }, "reg_translation",
    "float32")
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "reg_rotation", "float32")
  local scale = tf.constant(graph, { 1, 1, 1 }, "reg_scale", "float32")
  local output = tfa.losses.registration_loss(graph, translation, translation,
    rotation, rotation, scale, scale, { name = "registration_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "registration loss")
  assert_true(tfa.losses.RegistrationLoss == tfa.losses.registration_loss)
end)

test("normal_angular_error is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "angular_normals", "float32")
  local output = tfa.metrics.normal_angular_error(graph, normals, normals,
    { name = "normal_angular" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal angular error")
  assert_true(tfa.metrics.NormalAngularError ==
    tfa.metrics.normal_angular_error)
end)

test("normal_accuracy is one for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "accuracy_normals", "float32")
  local output = tfa.metrics.normal_accuracy(graph, normals, normals, 0.1,
    { name = "normal_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "normal accuracy")
  assert_true(tfa.metrics.NormalAccuracy == tfa.metrics.normal_accuracy)
end)

test("normal_rmse is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "rmse_normals", "float32")
  local output = tfa.metrics.normal_rmse(graph, normals, normals,
    { name = "normal_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal RMSE")
  assert_true(tfa.metrics.NormalRMSE == tfa.metrics.normal_rmse)
end)

test("normal_mae is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "mae_normals", "float32")
  local output = tfa.metrics.normal_mae(graph, normals, normals,
    { name = "normal_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal MAE")
  assert_true(tfa.metrics.NormalMAE == tfa.metrics.normal_mae)
end)

test("normal_outlier_rate is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "outlier_normals", "float32")
  local output = tfa.metrics.normal_outlier_rate(graph, normals, normals, 0.1,
    { name = "normal_outlier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal outlier rate")
  assert_true(tfa.metrics.NormalOutlierRate ==
    tfa.metrics.normal_outlier_rate)
end)

test("normal_cosine_loss is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "cosine_normals", "float32")
  local output = tfa.losses.normal_cosine_loss(graph, normals, normals,
    { name = "normal_cosine" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal cosine loss")
  assert_true(tfa.losses.NormalCosineLoss == tfa.losses.normal_cosine_loss)
end)

test("normal_l1 is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "normal_l1_normals", "float32")
  local output = tfa.losses.normal_l1(graph, normals, normals,
    { name = "normal_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal L1")
  assert_true(tfa.losses.NormalL1 == tfa.losses.normal_l1)
end)

test("normal_l2 is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "normal_l2_normals", "float32")
  local output = tfa.losses.normal_l2(graph, normals, normals,
    { name = "normal_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal L2")
  assert_true(tfa.losses.NormalL2 == tfa.losses.normal_l2)
end)

test("normal_angular_loss is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "normal_angular_normals", "float32")
  local output = tfa.losses.normal_angular_loss(graph, normals, normals,
    { name = "normal_angular_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal angular loss")
  assert_true(tfa.losses.NormalAngularLoss ==
    tfa.losses.normal_angular_loss)
end)

test("normal_consistency_loss is zero for equal normals", function()
  local graph = tf.Graph.new()
  local normals = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 } },
    "normal_consistency_normals", "float32")
  local output = tfa.losses.normal_consistency_loss(graph, normals, normals,
    { name = "normal_consistency" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "normal consistency loss")
  assert_true(tfa.losses.NormalConsistencyLoss ==
    tfa.losses.normal_consistency_loss)
end)

test("mesh_edge_length averages triangle edges", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "edge_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "edge_faces", "int32")
  local output = tfa.metrics.mesh_edge_length(graph, vertices, faces,
    { name = "mesh_edge_length" })
  local value = run(graph, {}, output)
  near(value, 1.138071, 1e-5, "mesh edge length")
  assert_true(tfa.metrics.MeshEdgeLength == tfa.metrics.mesh_edge_length)
end)

test("mesh_face_area computes triangle area", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "area_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "area_faces", "int32")
  local output = tfa.metrics.mesh_face_area(graph, vertices, faces,
    { name = "mesh_face_area" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-5, "mesh face area")
  assert_true(tfa.metrics.MeshFaceArea == tfa.metrics.mesh_face_area)
end)

test("mesh_face_perimeter computes triangle perimeter", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "perimeter_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "perimeter_faces", "int32")
  local output = tfa.metrics.mesh_face_perimeter(graph, vertices, faces,
    { name = "mesh_face_perimeter" })
  local value = run(graph, {}, output)
  near(value, 2 + math.sqrt(2), 1e-5, "mesh face perimeter")
  assert_true(tfa.metrics.MeshFacePerimeter == tfa.metrics.mesh_face_perimeter)
end)

test("mesh_triangle_aspect_ratio computes edge ratio", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "aspect_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "aspect_faces", "int32")
  local output = tfa.metrics.mesh_triangle_aspect_ratio(graph, vertices, faces,
    { name = "mesh_aspect" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-5, "mesh aspect ratio")
  assert_true(tfa.metrics.MeshTriangleAspectRatio ==
    tfa.metrics.mesh_triangle_aspect_ratio)
end)

test("mesh_surface_area sums face areas", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "surface_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "surface_faces", "int32")
  local output = tfa.metrics.mesh_surface_area(graph, vertices, faces,
    { name = "mesh_surface_area" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-5, "mesh surface area")
  assert_true(tfa.metrics.MeshSurfaceArea == tfa.metrics.mesh_surface_area)
end)

test("mesh_edge_length_loss squares edge lengths", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "edge_loss_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "edge_loss_faces", "int32")
  local output = tfa.losses.mesh_edge_length_loss(graph, vertices, faces,
    { name = "edge_loss" })
  local value = run(graph, {}, output)
  near(value, 4 / 3, 1e-5, "mesh edge length loss")
  assert_true(tfa.losses.MeshEdgeLengthLoss ==
    tfa.losses.mesh_edge_length_loss)
end)

test("mesh_face_area_loss squares face areas", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "area_loss_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "area_loss_faces", "int32")
  local output = tfa.losses.mesh_face_area_loss(graph, vertices, faces,
    { name = "area_loss" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-5, "mesh face area loss")
  assert_true(tfa.losses.MeshFaceAreaLoss ==
    tfa.losses.mesh_face_area_loss)
end)

test("mesh_perimeter_loss squares perimeters", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "perimeter_loss_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "perimeter_loss_faces",
    "int32")
  local output = tfa.losses.mesh_perimeter_loss(graph, vertices, faces,
    { name = "perimeter_loss" })
  local value = run(graph, {}, output)
  near(value, (2 + math.sqrt(2)) ^ 2, 1e-5, "mesh perimeter loss")
  assert_true(tfa.losses.MeshPerimeterLoss ==
    tfa.losses.mesh_perimeter_loss)
end)

test("mesh_aspect_ratio_loss squares aspect ratios", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "aspect_loss_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "aspect_loss_faces",
    "int32")
  local output = tfa.losses.mesh_aspect_ratio_loss(graph, vertices, faces,
    { name = "aspect_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-5, "mesh aspect-ratio loss")
  assert_true(tfa.losses.MeshAspectRatioLoss ==
    tfa.losses.mesh_aspect_ratio_loss)
end)

test("mesh_surface_area_loss squares total area", function()
  local graph = tf.Graph.new()
  local vertices = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } },
    "surface_loss_vertices", "float32")
  local faces = tf.constant(graph, { { 0, 1, 2 } }, "surface_loss_faces",
    "int32")
  local output = tfa.losses.mesh_surface_area_loss(graph, vertices, faces,
    { name = "surface_loss" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-5, "mesh surface-area loss")
  assert_true(tfa.losses.MeshSurfaceAreaLoss ==
    tfa.losses.mesh_surface_area_loss)
end)

test("box3d_center_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 1, 2, 3, 0 } },
    "center_boxes", "float32")
  local output = tfa.losses.box3d_center_loss(graph, boxes, boxes,
    { name = "box_center" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D center loss")
  assert_true(tfa.losses.Box3DCenterLoss == tfa.losses.box3d_center_loss)
end)

test("box3d_size_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 1, 2, 3, 0 } }, "size_boxes",
    "float32")
  local output = tfa.losses.box3d_size_loss(graph, boxes, boxes,
    { name = "box_size" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D size loss")
  assert_true(tfa.losses.Box3DSizeLoss == tfa.losses.box3d_size_loss)
end)

test("box3d_heading_loss is zero for equal headings", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 1, 2, 3, 0 } },
    "heading_boxes", "float32")
  local output = tfa.losses.box3d_heading_loss(graph, boxes, boxes,
    { name = "box_heading" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D heading loss")
  assert_true(tfa.losses.Box3DHeadingLoss == tfa.losses.box3d_heading_loss)
end)

test("box3d_volume_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 1, 2, 3, 0 } },
    "volume_boxes", "float32")
  local output = tfa.losses.box3d_volume_loss(graph, boxes, boxes,
    { name = "box_volume" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D volume loss")
  assert_true(tfa.losses.Box3DVolumeLoss == tfa.losses.box3d_volume_loss)
end)

test("box3d_distance_loss is zero for equal centers", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 1, 2, 3, 0 } },
    "distance_boxes", "float32")
  local output = tfa.losses.box3d_distance_loss(graph, boxes, boxes,
    { name = "box_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D distance loss")
  assert_true(tfa.losses.Box3DDistanceLoss == tfa.losses.box3d_distance_loss)
end)

test("box3d_center_distance is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "m_center_boxes", "float32")
  local output = tfa.metrics.box3d_center_distance(graph, boxes, boxes,
    { name = "box_center_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D center distance")
  assert_true(tfa.metrics.Box3DCenterDistance ==
    tfa.metrics.box3d_center_distance)
end)

test("box3d_size_rmse is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } }, "m_size_boxes",
    "float32")
  local output = tfa.metrics.box3d_size_rmse(graph, boxes, boxes,
    { name = "box_size_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D size RMSE")
  assert_true(tfa.metrics.Box3DSizeRMSE == tfa.metrics.box3d_size_rmse)
end)

test("box3d_heading_error is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "m_heading_boxes", "float32")
  local output = tfa.metrics.box3d_heading_error(graph, boxes, boxes,
    { name = "box_heading_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D heading error")
  assert_true(tfa.metrics.Box3DHeadingError ==
    tfa.metrics.box3d_heading_error)
end)

test("box3d_volume_error is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "m_volume_boxes", "float32")
  local output = tfa.metrics.box3d_volume_error(graph, boxes, boxes,
    { name = "box_volume_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D volume error")
  assert_true(tfa.metrics.Box3DVolumeError == tfa.metrics.box3d_volume_error)
end)

test("box3d_iou is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } }, "m_iou_boxes",
    "float32")
  local output = tfa.metrics.box3d_iou(graph, boxes, boxes, { name = "box_iou" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D IoU")
  assert_true(tfa.metrics.Box3DIoU == tfa.metrics.box3d_iou)
end)

test("box3d_surface_area_error is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "surface_area_boxes", "float32")
  local output = tfa.metrics.box3d_surface_area_error(graph, boxes, boxes,
    { name = "box_surface_area" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D surface area error")
  assert_true(tfa.metrics.Box3DSurfaceAreaError ==
    tfa.metrics.box3d_surface_area_error)
end)

test("box3d_diagonal_error is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diagonal_boxes", "float32")
  local output = tfa.metrics.box3d_diagonal_error(graph, boxes, boxes,
    { name = "box_diagonal" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D diagonal error")
  assert_true(tfa.metrics.Box3DDiagonalError ==
    tfa.metrics.box3d_diagonal_error)
end)

test("box3d_aspect_ratio_error is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "aspect_ratio_boxes", "float32")
  local output = tfa.metrics.box3d_aspect_ratio_error(graph, boxes, boxes,
    { name = "box_aspect_ratio" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D aspect-ratio error")
  assert_true(tfa.metrics.Box3DAspectRatioError ==
    tfa.metrics.box3d_aspect_ratio_error)
end)

test("box3d_center_rmse is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "center_rmse_boxes", "float32")
  local output = tfa.metrics.box3d_center_rmse(graph, boxes, boxes,
    { name = "box_center_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D center RMSE")
  assert_true(tfa.metrics.Box3DCenterRMSE == tfa.metrics.box3d_center_rmse)
end)

test("box3d_size_mae is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "size_mae_boxes", "float32")
  local output = tfa.metrics.box3d_size_mae(graph, boxes, boxes,
    { name = "box_size_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D size MAE")
  assert_true(tfa.metrics.Box3DSizeMAE == tfa.metrics.box3d_size_mae)
end)

test("box3d_surface_area_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "surface_loss_boxes", "float32")
  local output = tfa.losses.box3d_surface_area_loss(graph, boxes, boxes,
    { name = "box_surface_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D surface-area loss")
  assert_true(tfa.losses.Box3DSurfaceAreaLoss ==
    tfa.losses.box3d_surface_area_loss)
end)

test("box3d_diagonal_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diagonal_loss_boxes", "float32")
  local output = tfa.losses.box3d_diagonal_loss(graph, boxes, boxes,
    { name = "box_diagonal_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D diagonal loss")
  assert_true(tfa.losses.Box3DDiagonalLoss ==
    tfa.losses.box3d_diagonal_loss)
end)

test("box3d_aspect_ratio_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "aspect_loss_boxes", "float32")
  local output = tfa.losses.box3d_aspect_ratio_loss(graph, boxes, boxes,
    { name = "box_aspect_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D aspect-ratio loss")
  assert_true(tfa.losses.Box3DAspectRatioLoss ==
    tfa.losses.box3d_aspect_ratio_loss)
end)

test("box3d_center_l1 is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "center_l1_boxes", "float32")
  local output = tfa.losses.box3d_center_l1(graph, boxes, boxes,
    { name = "box_center_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D center L1")
  assert_true(tfa.losses.Box3DCenterL1 == tfa.losses.box3d_center_l1)
end)

test("box3d_size_l1 is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "size_l1_boxes", "float32")
  local output = tfa.losses.box3d_size_l1(graph, boxes, boxes,
    { name = "box_size_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D size L1")
  assert_true(tfa.losses.Box3DSizeL1 == tfa.losses.box3d_size_l1)
end)

test("box3d_center_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "center_acc_boxes", "float32")
  local output = tfa.metrics.box3d_center_accuracy(graph, boxes, boxes, 0.1,
    { name = "box_center_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D center accuracy")
  assert_true(tfa.metrics.Box3DCenterAccuracy ==
    tfa.metrics.box3d_center_accuracy)
end)

test("box3d_size_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "size_acc_boxes", "float32")
  local output = tfa.metrics.box3d_size_accuracy(graph, boxes, boxes, 0.1,
    { name = "box_size_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D size accuracy")
  assert_true(tfa.metrics.Box3DSizeAccuracy ==
    tfa.metrics.box3d_size_accuracy)
end)

test("box3d_heading_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "heading_acc_boxes", "float32")
  local output = tfa.metrics.box3d_heading_accuracy(graph, boxes, boxes, 0.1,
    { name = "box_heading_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D heading accuracy")
  assert_true(tfa.metrics.Box3DHeadingAccuracy ==
    tfa.metrics.box3d_heading_accuracy)
end)

test("box3d_volume_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "volume_acc_boxes", "float32")
  local output = tfa.metrics.box3d_volume_accuracy(graph, boxes, boxes, 0.1,
    { name = "box_volume_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D volume accuracy")
  assert_true(tfa.metrics.Box3DVolumeAccuracy ==
    tfa.metrics.box3d_volume_accuracy)
end)

test("box3d_diagonal_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diagonal_acc_boxes", "float32")
  local output = tfa.metrics.box3d_diagonal_accuracy(graph, boxes, boxes, 0.1,
    { name = "box_diagonal_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D diagonal accuracy")
  assert_true(tfa.metrics.Box3DDiagonalAccuracy ==
    tfa.metrics.box3d_diagonal_accuracy)
end)

test("box3d_iou_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_acc_boxes", "float32")
  local output = tfa.metrics.box3d_iou_accuracy(graph, boxes, boxes, 0.5,
    { name = "box_iou_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D IoU accuracy")
  assert_true(tfa.metrics.Box3DIoUAccuracy == tfa.metrics.box3d_iou_accuracy)
end)

test("box3d_iou_outlier_rate is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_outlier_boxes", "float32")
  local output = tfa.metrics.box3d_iou_outlier_rate(graph, boxes, boxes, 0.5,
    { name = "box_iou_outlier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU outlier rate")
  assert_true(tfa.metrics.Box3DIoUOutlierRate ==
    tfa.metrics.box3d_iou_outlier_rate)
end)

test("box3d_iou_mae is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_mae_boxes", "float32")
  local output = tfa.metrics.box3d_iou_mae(graph, boxes, boxes,
    { name = "box_iou_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU MAE")
  assert_true(tfa.metrics.Box3DIoUMAE == tfa.metrics.box3d_iou_mae)
end)

test("box3d_iou_rmse is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_rmse_boxes", "float32")
  local output = tfa.metrics.box3d_iou_rmse(graph, boxes, boxes,
    { name = "box_iou_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU RMSE")
  assert_true(tfa.metrics.Box3DIoURMSE == tfa.metrics.box3d_iou_rmse)
end)

test("box3d_iou_min is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_min_boxes", "float32")
  local output = tfa.metrics.box3d_iou_min(graph, boxes, boxes,
    { name = "box_iou_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D minimum IoU")
  assert_true(tfa.metrics.Box3DIoUMin == tfa.metrics.box3d_iou_min)
end)

test("box3d_iou_max is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_max_boxes", "float32")
  local output = tfa.metrics.box3d_iou_max(graph, boxes, boxes,
    { name = "box_iou_max" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D maximum IoU")
  assert_true(tfa.metrics.Box3DIoUMax == tfa.metrics.box3d_iou_max)
end)

test("box3d_iou_variance is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_variance_boxes", "float32")
  local output = tfa.metrics.box3d_iou_variance(graph, boxes, boxes,
    { name = "box_iou_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU variance")
  assert_true(tfa.metrics.Box3DIoUVariance == tfa.metrics.box3d_iou_variance)
end)

test("box3d_iou_std is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_std_boxes", "float32")
  local output = tfa.metrics.box3d_iou_std(graph, boxes, boxes,
    { name = "box_iou_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU standard deviation")
  assert_true(tfa.metrics.Box3DIoUStd == tfa.metrics.box3d_iou_std)
end)

test("box3d_center_distance_max is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "center_max_boxes", "float32")
  local output = tfa.metrics.box3d_center_distance_max(graph, boxes, boxes,
    { name = "box_center_max" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D maximum center distance")
  assert_true(tfa.metrics.Box3DCenterDistanceMax ==
    tfa.metrics.box3d_center_distance_max)
end)

test("box3d_size_error_max is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "size_error_max_boxes", "float32")
  local output = tfa.metrics.box3d_size_error_max(graph, boxes, boxes,
    { name = "box_size_error_max" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D maximum size error")
  assert_true(tfa.metrics.Box3DSizeErrorMax ==
    tfa.metrics.box3d_size_error_max)
end)

test("box3d_iou_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "iou_loss_boxes", "float32")
  local output = tfa.losses.box3d_iou_loss(graph, boxes, boxes,
    { name = "box_iou_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D IoU loss")
  assert_true(tfa.losses.Box3DIoULoss == tfa.losses.box3d_iou_loss)
end)

test("box3d_giou_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "giou_loss_boxes", "float32")
  local output = tfa.losses.box3d_giou_loss(graph, boxes, boxes,
    { name = "box_giou_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D GIoU loss")
  assert_true(tfa.losses.Box3DGIoULoss == tfa.losses.box3d_giou_loss)
end)

test("box3d_diou_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diou_loss_boxes", "float32")
  local output = tfa.losses.box3d_diou_loss(graph, boxes, boxes,
    { name = "box_diou_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D DIoU loss")
  assert_true(tfa.losses.Box3DDIoULoss == tfa.losses.box3d_diou_loss)
end)

test("box3d_heading_cosine_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "heading_cosine_boxes", "float32")
  local output = tfa.losses.box3d_heading_cosine_loss(graph, boxes, boxes,
    { name = "box_heading_cosine" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D heading cosine loss")
  assert_true(tfa.losses.Box3DHeadingCosineLoss ==
    tfa.losses.box3d_heading_cosine_loss)
end)

test("box3d_center_rmse_loss is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "center_rmse_boxes", "float32")
  local output = tfa.losses.box3d_center_rmse_loss(graph, boxes, boxes,
    { name = "box_center_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D center RMSE loss")
  assert_true(tfa.losses.Box3DCenterRMSELoss ==
    tfa.losses.box3d_center_rmse_loss)
end)

test("box3d_giou is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } }, "giou_boxes",
    "float32")
  local output = tfa.metrics.box3d_giou(graph, boxes, boxes,
    { name = "box_giou" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D GIoU")
  assert_true(tfa.metrics.Box3DGIoU == tfa.metrics.box3d_giou)
end)

test("box3d_diou is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } }, "diou_boxes",
    "float32")
  local output = tfa.metrics.box3d_diou(graph, boxes, boxes,
    { name = "box_diou" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D DIoU")
  assert_true(tfa.metrics.Box3DDIoU == tfa.metrics.box3d_diou)
end)

test("box3d_giou_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "giou_accuracy_boxes", "float32")
  local output = tfa.metrics.box3d_giou_accuracy(graph, boxes, boxes, 0.5,
    { name = "box_giou_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D GIoU accuracy")
  assert_true(tfa.metrics.Box3DGIoUAccuracy ==
    tfa.metrics.box3d_giou_accuracy)
end)

test("box3d_diou_accuracy is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diou_accuracy_boxes", "float32")
  local output = tfa.metrics.box3d_diou_accuracy(graph, boxes, boxes, 0.5,
    { name = "box_diou_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D DIoU accuracy")
  assert_true(tfa.metrics.Box3DDIoUAccuracy ==
    tfa.metrics.box3d_diou_accuracy)
end)

test("box3d_diou_mae is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diou_mae_boxes", "float32")
  local output = tfa.metrics.box3d_diou_mae(graph, boxes, boxes,
    { name = "box_diou_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D DIoU MAE")
  assert_true(tfa.metrics.Box3DDIoUMAE == tfa.metrics.box3d_diou_mae)
end)

test("box3d_giou_mae is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "giou_mae_boxes", "float32")
  local output = tfa.metrics.box3d_giou_mae(graph, boxes, boxes,
    { name = "box_giou_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D GIoU MAE")
  assert_true(tfa.metrics.Box3DGIoUMAE == tfa.metrics.box3d_giou_mae)
end)

test("box3d_giou_min is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "giou_min_boxes", "float32")
  local output = tfa.metrics.box3d_giou_min(graph, boxes, boxes,
    { name = "box_giou_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D minimum GIoU")
  assert_true(tfa.metrics.Box3DGIoUMin == tfa.metrics.box3d_giou_min)
end)

test("box3d_diou_min is one for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diou_min_boxes", "float32")
  local output = tfa.metrics.box3d_diou_min(graph, boxes, boxes,
    { name = "box_diou_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "3D minimum DIoU")
  assert_true(tfa.metrics.Box3DDIoUMin == tfa.metrics.box3d_diou_min)
end)

test("box3d_giou_std is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "giou_std_boxes", "float32")
  local output = tfa.metrics.box3d_giou_std(graph, boxes, boxes,
    { name = "box_giou_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D GIoU standard deviation")
  assert_true(tfa.metrics.Box3DGIoUStd == tfa.metrics.box3d_giou_std)
end)

test("box3d_diou_std is zero for equal boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { 0, 0, 0, 2, 4, 6, 0 } },
    "diou_std_boxes", "float32")
  local output = tfa.metrics.box3d_diou_std(graph, boxes, boxes,
    { name = "box_diou_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "3D DIoU standard deviation")
  assert_true(tfa.metrics.Box3DDIoUStd == tfa.metrics.box3d_diou_std)
end)

test("rotation_matrix_rmse is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "rmse_rotation", "float32")
  local output = tfa.metrics.rotation_matrix_rmse(graph, rotation, rotation,
    { name = "rotation_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation matrix RMSE")
  assert_true(tfa.metrics.RotationMatrixRMSE ==
    tfa.metrics.rotation_matrix_rmse)
end)

test("rotation_matrix_mae is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "mae_rotation", "float32")
  local output = tfa.metrics.rotation_matrix_mae(graph, rotation, rotation,
    { name = "rotation_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation matrix MAE")
  assert_true(tfa.metrics.RotationMatrixMAE ==
    tfa.metrics.rotation_matrix_mae)
end)

test("rotation_orthogonality_error is zero for identity", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "orthogonality_rotation", "float32")
  local output = tfa.metrics.rotation_orthogonality_error(graph, rotation,
    { name = "orthogonality" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "orthogonality error")
  assert_true(tfa.metrics.RotationOrthogonalityError ==
    tfa.metrics.rotation_orthogonality_error)
end)

test("rotation_determinant_error is zero for identity", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "determinant_rotation", "float32")
  local output = tfa.metrics.rotation_determinant_error(graph, rotation,
    { name = "determinant_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "determinant error")
  assert_true(tfa.metrics.RotationDeterminantError ==
    tfa.metrics.rotation_determinant_error)
end)

test("rotation_determinant_accuracy is one for identity", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "determinant_accuracy_rotation", "float32")
  local output = tfa.metrics.rotation_determinant_accuracy(graph, rotation,
    0.1, { name = "determinant_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 0, "determinant accuracy")
  assert_true(tfa.metrics.RotationDeterminantAccuracy ==
    tfa.metrics.rotation_determinant_accuracy)
end)

test("rotation_matrix_l1 is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "l1_rotation", "float32")
  local output = tfa.losses.rotation_matrix_l1(graph, rotation, rotation,
    { name = "rotation_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation matrix L1")
  assert_true(tfa.losses.RotationMatrixL1 == tfa.losses.rotation_matrix_l1)
end)

test("rotation_matrix_l2 is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "l2_rotation", "float32")
  local output = tfa.losses.rotation_matrix_l2(graph, rotation, rotation,
    { name = "rotation_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "rotation matrix L2")
  assert_true(tfa.losses.RotationMatrixL2 == tfa.losses.rotation_matrix_l2)
end)

test("rotation_orthogonality_loss is zero for identity", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "orthogonality_loss_rotation", "float32")
  local output = tfa.losses.rotation_orthogonality_loss(graph, rotation,
    { name = "orthogonality_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "orthogonality loss")
  assert_true(tfa.losses.RotationOrthogonalityLoss ==
    tfa.losses.rotation_orthogonality_loss)
end)

test("rotation_determinant_loss is zero for identity", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "determinant_loss_rotation", "float32")
  local output = tfa.losses.rotation_determinant_loss(graph, rotation,
    { name = "determinant_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "determinant loss")
  assert_true(tfa.losses.RotationDeterminantLoss ==
    tfa.losses.rotation_determinant_loss)
end)

test("rotation_geodesic_loss is zero for equal rotations", function()
  local graph = tf.Graph.new()
  local rotation = tf.constant(graph, { { 1, 0, 0 }, { 0, 1, 0 },
    { 0, 0, 1 } }, "geodesic_rotation", "float32")
  local output = tfa.losses.rotation_geodesic_loss(graph, rotation, rotation,
    { name = "geodesic_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "geodesic loss")
  assert_true(tfa.losses.RotationGeodesicLoss ==
    tfa.losses.rotation_geodesic_loss)
end)

test("quaternion_angular_error is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qa_quaternion",
    "float32")
  local output = tfa.metrics.quaternion_angular_error(graph, quaternion,
    quaternion, { name = "quaternion_angular" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion angular error")
  assert_true(tfa.metrics.QuaternionAngularError ==
    tfa.metrics.quaternion_angular_error)
end)

test("quaternion_distance is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qd_quaternion",
    "float32")
  local output = tfa.metrics.quaternion_distance(graph, quaternion, quaternion,
    { name = "quaternion_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion distance")
  assert_true(tfa.metrics.QuaternionDistance ==
    tfa.metrics.quaternion_distance)
end)

test("quaternion_norm_error is zero for unit quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qn_quaternion",
    "float32")
  local output = tfa.metrics.quaternion_norm_error(graph, quaternion,
    quaternion, { name = "quaternion_norm" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion norm error")
  assert_true(tfa.metrics.QuaternionNormError ==
    tfa.metrics.quaternion_norm_error)
end)

test("quaternion_accuracy is one for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qacc_quaternion",
    "float32")
  local output = tfa.metrics.quaternion_accuracy(graph, quaternion, quaternion,
    0.1, { name = "quaternion_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "quaternion accuracy")
  assert_true(tfa.metrics.QuaternionAccuracy ==
    tfa.metrics.quaternion_accuracy)
end)

test("quaternion_dot is one for equal unit quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qdot_quaternion",
    "float32")
  local output = tfa.metrics.quaternion_dot(graph, quaternion, quaternion,
    { name = "quaternion_dot" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "quaternion dot")
  assert_true(tfa.metrics.QuaternionDot == tfa.metrics.quaternion_dot)
end)

test("quaternion_l1 is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "ql1_quaternion",
    "float32")
  local output = tfa.losses.quaternion_l1(graph, quaternion, quaternion,
    { name = "quaternion_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion L1")
  assert_true(tfa.losses.QuaternionL1 == tfa.losses.quaternion_l1)
end)

test("quaternion_l2 is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "ql2_quaternion",
    "float32")
  local output = tfa.losses.quaternion_l2(graph, quaternion, quaternion,
    { name = "quaternion_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion L2")
  assert_true(tfa.losses.QuaternionL2 == tfa.losses.quaternion_l2)
end)

test("quaternion_cosine_loss is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qc_quaternion",
    "float32")
  local output = tfa.losses.quaternion_cosine_loss(graph, quaternion,
    quaternion, { name = "quaternion_cosine" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion cosine loss")
  assert_true(tfa.losses.QuaternionCosineLoss ==
    tfa.losses.quaternion_cosine_loss)
end)

test("quaternion_angular_loss is zero for equal quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qa_loss_quaternion",
    "float32")
  local output = tfa.losses.quaternion_angular_loss(graph, quaternion,
    quaternion, { name = "quaternion_angular_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion angular loss")
  assert_true(tfa.losses.QuaternionAngularLoss ==
    tfa.losses.quaternion_angular_loss)
end)

test("quaternion_norm_loss is zero for unit quaternions", function()
  local graph = tf.Graph.new()
  local quaternion = tf.constant(graph, { { 1, 0, 0, 0 } }, "qn_loss_quaternion",
    "float32")
  local output = tfa.losses.quaternion_norm_loss(graph, quaternion,
    quaternion, { name = "quaternion_norm_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "quaternion norm loss")
  assert_true(tfa.losses.QuaternionNormLoss ==
    tfa.losses.quaternion_norm_loss)
end)

test("signal_energy sums squared amplitudes", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "energy_signal",
    "float32")
  local output = tfa.metrics.signal_energy(graph, signal,
    { name = "signal_energy" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "signal energy")
  assert_true(tfa.metrics.SignalEnergy == tfa.metrics.signal_energy)
end)

test("root_mean_square computes RMS", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "rms_signal", "float32")
  local output = tfa.metrics.root_mean_square(graph, signal,
    { name = "root_mean_square" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "root mean square")
  assert_true(tfa.metrics.RootMeanSquare == tfa.metrics.root_mean_square)
end)

test("crest_factor compares peak to RMS", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "crest_signal",
    "float32")
  local output = tfa.metrics.crest_factor(graph, signal,
    { name = "crest_factor" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "crest factor")
  assert_true(tfa.metrics.CrestFactor == tfa.metrics.crest_factor)
end)

test("rms_error is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "rms_error_signal",
    "float32")
  local output = tfa.metrics.rms_error(graph, signal, signal,
    { name = "rms_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "RMS error")
  assert_true(tfa.metrics.RMSError == tfa.metrics.rms_error)
end)

test("signal_to_noise_ratio is large for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "snr_signal", "float32")
  local output = tfa.metrics.signal_to_noise_ratio(graph, signal, signal,
    { name = "snr" })
  local value = run(graph, {}, output)
  assert_true(value > 100, "signal-to-noise ratio")
  assert_true(tfa.metrics.SignalToNoiseRatio ==
    tfa.metrics.signal_to_noise_ratio)
end)

test("signal_l1 is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "signal_l1_input",
    "float32")
  local output = tfa.losses.signal_l1(graph, signal, signal,
    { name = "signal_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "signal L1")
  assert_true(tfa.losses.SignalL1 == tfa.losses.signal_l1)
end)

test("signal_l2 is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "signal_l2_input",
    "float32")
  local output = tfa.losses.signal_l2(graph, signal, signal,
    { name = "signal_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "signal L2")
  assert_true(tfa.losses.SignalL2 == tfa.losses.signal_l2)
end)

test("signal_rmse is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "signal_rmse_input",
    "float32")
  local output = tfa.losses.signal_rmse(graph, signal, signal,
    { name = "signal_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "signal RMSE")
  assert_true(tfa.losses.SignalRMSE == tfa.losses.signal_rmse)
end)

test("signal_cosine_loss is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "signal_cosine_input",
    "float32")
  local output = tfa.losses.signal_cosine_loss(graph, signal, signal,
    { name = "signal_cosine" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "signal cosine loss")
  assert_true(tfa.losses.SignalCosineLoss == tfa.losses.signal_cosine_loss)
end)

test("signal_snr_loss is negative for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "signal_snr_input",
    "float32")
  local output = tfa.losses.signal_snr_loss(graph, signal, signal,
    { name = "signal_snr" })
  local value = run(graph, {}, output)
  assert_true(value < -100, "signal SNR loss")
  assert_true(tfa.losses.SignalSNRLoss == tfa.losses.signal_snr_loss)
end)

test("peak_amplitude returns maximum absolute value", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "peak_signal", "float32")
  local output = tfa.metrics.peak_amplitude(graph, signal,
    { name = "peak_amplitude" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "peak amplitude")
  assert_true(tfa.metrics.PeakAmplitude == tfa.metrics.peak_amplitude)
end)

test("average_magnitude returns mean absolute value", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "average_signal", "float32")
  local output = tfa.metrics.average_magnitude(graph, signal,
    { name = "average_magnitude" })
  local value = run(graph, {}, output)
  near(value, 5 / 3, 1e-6, "average magnitude")
  assert_true(tfa.metrics.AverageMagnitude == tfa.metrics.average_magnitude)
end)

test("dynamic_range returns max minus min", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "range_signal", "float32")
  local output = tfa.metrics.dynamic_range(graph, signal,
    { name = "dynamic_range" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "dynamic range")
  assert_true(tfa.metrics.DynamicRange == tfa.metrics.dynamic_range)
end)

test("rms_to_peak_ratio returns RMS over peak", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "ratio_signal", "float32")
  local output = tfa.metrics.rms_to_peak_ratio(graph, signal,
    { name = "rms_to_peak" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(3) / 2, 1e-6, "RMS-to-peak ratio")
  assert_true(tfa.metrics.RMSToPeakRatio == tfa.metrics.rms_to_peak_ratio)
end)

test("zero_crossing_rate counts sign changes", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 1, -1 }, "crossing_signal",
    "float32")
  local output = tfa.metrics.zero_crossing_rate(graph, signal,
    { length = 4, name = "zero_crossing" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "zero crossing rate")
  assert_true(tfa.metrics.ZeroCrossingRate == tfa.metrics.zero_crossing_rate)
end)

test("signal_gradient_loss squares adjacent differences", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 4 }, "gradient_signal", "float32")
  local output = tfa.losses.signal_gradient_loss(graph, signal,
    { length = 3, name = "signal_gradient" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "signal gradient loss")
  assert_true(tfa.losses.SignalGradientLoss ==
    tfa.losses.signal_gradient_loss)
end)

test("signal_smoothness_loss squares second differences", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 4 }, "smooth_signal", "float32")
  local output = tfa.losses.signal_smoothness_loss(graph, signal,
    { length = 3, name = "signal_smoothness" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "signal smoothness loss")
  assert_true(tfa.losses.SignalSmoothnessLoss ==
    tfa.losses.signal_smoothness_loss)
end)

test("signal_energy_loss is mean squared amplitude", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 4 }, "energy_loss_signal",
    "float32")
  local output = tfa.losses.signal_energy_loss(graph, signal,
    { name = "signal_energy" })
  local value = run(graph, {}, output)
  near(value, 7, 1e-6, "signal energy loss")
  assert_true(tfa.losses.SignalEnergyLoss == tfa.losses.signal_energy_loss)
end)

test("signal_peak_loss is squared peak amplitude", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "peak_loss_signal",
    "float32")
  local output = tfa.losses.signal_peak_loss(graph, signal,
    { name = "signal_peak" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "signal peak loss")
  assert_true(tfa.losses.SignalPeakLoss == tfa.losses.signal_peak_loss)
end)

test("signal_dynamic_range_loss is squared range", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -2, 2 }, "range_loss_signal",
    "float32")
  local output = tfa.losses.signal_dynamic_range_loss(graph, signal,
    { name = "signal_range" })
  local value = run(graph, {}, output)
  near(value, 16, 1e-6, "signal dynamic-range loss")
  assert_true(tfa.losses.SignalDynamicRangeLoss ==
    tfa.losses.signal_dynamic_range_loss)
end)

test("signal_positive_ratio counts positive samples", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 0, 2 }, "positive_signal",
    "float32")
  local output = tfa.metrics.signal_positive_ratio(graph, signal,
    { name = "positive_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "signal positive ratio")
  assert_true(tfa.metrics.SignalPositiveRatio ==
    tfa.metrics.signal_positive_ratio)
end)

test("signal_negative_ratio counts negative samples", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 0, 2 }, "negative_signal",
    "float32")
  local output = tfa.metrics.signal_negative_ratio(graph, signal,
    { name = "negative_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "signal negative ratio")
  assert_true(tfa.metrics.SignalNegativeRatio ==
    tfa.metrics.signal_negative_ratio)
end)

test("signal_zero_ratio counts zero samples", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 0, 2 }, "zero_signal", "float32")
  local output = tfa.metrics.signal_zero_ratio(graph, signal,
    { name = "zero_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "signal zero ratio")
  assert_true(tfa.metrics.SignalZeroRatio == tfa.metrics.signal_zero_ratio)
end)

test("signal_gradient_energy measures adjacent energy", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 0, 2 }, "gradient_energy_signal",
    "float32")
  local output = tfa.metrics.signal_gradient_energy(graph, signal,
    { length = 4, name = "gradient_energy" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "signal gradient energy")
  assert_true(tfa.metrics.SignalGradientEnergy ==
    tfa.metrics.signal_gradient_energy)
end)

test("signal_smoothness measures second differences", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, -1, 0, 2 }, "smoothness_signal",
    "float32")
  local output = tfa.metrics.signal_smoothness(graph, signal,
    { length = 4, name = "smoothness" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "signal smoothness")
  assert_true(tfa.metrics.SignalSmoothness == tfa.metrics.signal_smoothness)
end)

test("signal_mean_absolute_difference is zero for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 3 }, "mad_signal", "float32")
  local output = tfa.metrics.signal_mean_absolute_difference(graph, signal,
    signal, { name = "signal_mad" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "signal mean absolute difference")
  assert_true(tfa.metrics.SignalMeanAbsoluteDifference ==
    tfa.metrics.signal_mean_absolute_difference)
end)

test("signal_variance computes population variance", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 3 }, "variance_signal",
    "float32")
  local output = tfa.metrics.signal_variance(graph, signal,
    { name = "signal_variance" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "signal variance")
  assert_true(tfa.metrics.SignalVariance == tfa.metrics.signal_variance)
end)

test("signal_covariance computes population covariance", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 3 }, "covariance_signal",
    "float32")
  local output = tfa.metrics.signal_covariance(graph, signal, signal,
    { name = "signal_covariance" })
  local value = run(graph, {}, output)
  near(value, 2 / 3, 1e-6, "signal covariance")
  assert_true(tfa.metrics.SignalCovariance == tfa.metrics.signal_covariance)
end)

test("signal_correlation is one for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 3 }, "correlation_signal",
    "float32")
  local output = tfa.metrics.signal_correlation(graph, signal, signal,
    { name = "signal_correlation" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "signal correlation")
  assert_true(tfa.metrics.SignalCorrelation == tfa.metrics.signal_correlation)
end)

test("signal_cosine_similarity is one for equal signals", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { 1, 2, 3 }, "cosine_signal", "float32")
  local output = tfa.metrics.signal_cosine_similarity(graph, signal, signal,
    { name = "signal_cosine" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "signal cosine similarity")
  assert_true(tfa.metrics.SignalCosineSimilarity ==
    tfa.metrics.signal_cosine_similarity)
end)

test("histogram_mean computes weighted mean", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_mean_counts", "float32")
  local bins = tf.constant(graph, { 0, 1 }, "hist_mean_bins", "float32")
  local output = tfa.metrics.histogram_mean(graph, counts, bins,
    { name = "histogram_mean" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "histogram mean")
  assert_true(tfa.metrics.HistogramMean == tfa.metrics.histogram_mean)
end)

test("histogram_std computes weighted standard deviation", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_std_counts", "float32")
  local bins = tf.constant(graph, { 0, 1 }, "hist_std_bins", "float32")
  local output = tfa.metrics.histogram_std(graph, counts, bins,
    { name = "histogram_std" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "histogram standard deviation")
  assert_true(tfa.metrics.HistogramStd == tfa.metrics.histogram_std)
end)

test("histogram_entropy computes entropy", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_entropy_counts", "float32")
  local bins = tf.constant(graph, { 0, 1 }, "hist_entropy_bins", "float32")
  local output = tfa.metrics.histogram_entropy(graph, counts, bins,
    { name = "histogram_entropy" })
  local value = run(graph, {}, output)
  near(value, math.log(2), 1e-6, "histogram entropy")
  assert_true(tfa.metrics.HistogramEntropy == tfa.metrics.histogram_entropy)
end)

test("histogram_skewness is zero for symmetric histogram", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_skew_counts", "float32")
  local bins = tf.constant(graph, { 0, 1 }, "hist_skew_bins", "float32")
  local output = tfa.metrics.histogram_skewness(graph, counts, bins,
    { name = "histogram_skewness" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram skewness")
  assert_true(tfa.metrics.HistogramSkewness == tfa.metrics.histogram_skewness)
end)

test("histogram_kurtosis computes fourth standardized moment", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_kurt_counts", "float32")
  local bins = tf.constant(graph, { 0, 1 }, "hist_kurt_bins", "float32")
  local output = tfa.metrics.histogram_kurtosis(graph, counts, bins,
    { name = "histogram_kurtosis" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "histogram kurtosis")
  assert_true(tfa.metrics.HistogramKurtosis == tfa.metrics.histogram_kurtosis)
end)

test("histogram_l1_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_l1_counts", "float32")
  local output = tfa.metrics.histogram_l1_distance(graph, counts, counts,
    { name = "histogram_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram L1 distance")
  assert_true(tfa.metrics.HistogramL1Distance ==
    tfa.metrics.histogram_l1_distance)
end)

test("histogram_l2_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_l2_counts", "float32")
  local output = tfa.metrics.histogram_l2_distance(graph, counts, counts,
    { name = "histogram_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram L2 distance")
  assert_true(tfa.metrics.HistogramL2Distance ==
    tfa.metrics.histogram_l2_distance)
end)

test("histogram_cross_entropy equals entropy for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_ce_counts", "float32")
  local output = tfa.metrics.histogram_cross_entropy(graph, counts, counts,
    { name = "histogram_ce" })
  local value = run(graph, {}, output)
  near(value, math.log(2), 1e-6, "histogram cross entropy")
  assert_true(tfa.metrics.HistogramCrossEntropy ==
    tfa.metrics.histogram_cross_entropy)
end)

test("histogram_kl_divergence is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_kl_counts", "float32")
  local output = tfa.metrics.histogram_kl_divergence(graph, counts, counts,
    { name = "histogram_kl" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram KL divergence")
  assert_true(tfa.metrics.HistogramKLDivergence ==
    tfa.metrics.histogram_kl_divergence)
end)

test("histogram_jensen_shannon_divergence is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hist_js_counts", "float32")
  local output = tfa.metrics.histogram_jensen_shannon_divergence(graph, counts,
    counts, { name = "histogram_js" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Jensen-Shannon divergence")
  assert_true(tfa.metrics.HistogramJensenShannonDivergence ==
    tfa.metrics.histogram_jensen_shannon_divergence)
end)

test("histogram_l1_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hl1_counts", "float32")
  local output = tfa.losses.histogram_l1_loss(graph, counts, counts,
    { name = "histogram_l1_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram L1 loss")
  assert_true(tfa.losses.HistogramL1Loss == tfa.losses.histogram_l1_loss)
end)

test("histogram_l2_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hl2_counts", "float32")
  local output = tfa.losses.histogram_l2_loss(graph, counts, counts,
    { name = "histogram_l2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram L2 loss")
  assert_true(tfa.losses.HistogramL2Loss == tfa.losses.histogram_l2_loss)
end)

test("histogram_cross_entropy_loss equals entropy for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hce_counts", "float32")
  local output = tfa.losses.histogram_cross_entropy_loss(graph, counts,
    counts, { name = "histogram_cross_entropy" })
  local value = run(graph, {}, output)
  near(value, math.log(2), 1e-6, "histogram cross-entropy loss")
  assert_true(tfa.losses.HistogramCrossEntropyLoss ==
    tfa.losses.histogram_cross_entropy_loss)
end)

test("histogram_kl_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hkl_counts", "float32")
  local output = tfa.losses.histogram_kl_loss(graph, counts, counts,
    { name = "histogram_kl_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram KL loss")
  assert_true(tfa.losses.HistogramKLLoss == tfa.losses.histogram_kl_loss)
end)

test("histogram_jensen_shannon_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hjs_counts", "float32")
  local output = tfa.losses.histogram_jensen_shannon_loss(graph, counts,
    counts, { name = "histogram_js_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Jensen-Shannon loss")
  assert_true(tfa.losses.HistogramJensenShannonLoss ==
    tfa.losses.histogram_jensen_shannon_loss)
end)

test("histogram_chi_square_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "chi_counts", "float32")
  local output = tfa.metrics.histogram_chi_square_distance(graph, counts,
    counts, { name = "histogram_chi" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram chi-square distance")
  assert_true(tfa.metrics.HistogramChiSquareDistance ==
    tfa.metrics.histogram_chi_square_distance)
end)

test("histogram_bhattacharyya_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "bhattacharyya_counts",
    "float32")
  local output = tfa.metrics.histogram_bhattacharyya_distance(graph, counts,
    counts, { name = "histogram_bhattacharyya" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Bhattacharyya distance")
  assert_true(tfa.metrics.HistogramBhattacharyyaDistance ==
    tfa.metrics.histogram_bhattacharyya_distance)
end)

test("histogram_hellinger_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hellinger_counts", "float32")
  local output = tfa.metrics.histogram_hellinger_distance(graph, counts,
    counts, { name = "histogram_hellinger" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Hellinger distance")
  assert_true(tfa.metrics.HistogramHellingerDistance ==
    tfa.metrics.histogram_hellinger_distance)
end)

test("histogram_total_variation_distance is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "tv_counts", "float32")
  local output = tfa.metrics.histogram_total_variation_distance(graph, counts,
    counts, { name = "histogram_tv" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram total variation distance")
  assert_true(tfa.metrics.HistogramTotalVariationDistance ==
    tfa.metrics.histogram_total_variation_distance)
end)

test("histogram_overlap is one for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "overlap_counts", "float32")
  local output = tfa.metrics.histogram_overlap(graph, counts, counts,
    { name = "histogram_overlap" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "histogram overlap")
  assert_true(tfa.metrics.HistogramOverlap == tfa.metrics.histogram_overlap)
end)

test("histogram_chi_square_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "chi_loss_counts", "float32")
  local output = tfa.losses.histogram_chi_square_loss(graph, counts, counts,
    { name = "histogram_chi_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram chi-square loss")
  assert_true(tfa.losses.HistogramChiSquareLoss ==
    tfa.losses.histogram_chi_square_loss)
end)

test("histogram_bhattacharyya_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "bh_loss_counts", "float32")
  local output = tfa.losses.histogram_bhattacharyya_loss(graph, counts,
    counts, { name = "histogram_bh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Bhattacharyya loss")
  assert_true(tfa.losses.HistogramBhattacharyyaLoss ==
    tfa.losses.histogram_bhattacharyya_loss)
end)

test("histogram_hellinger_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "hellinger_loss_counts",
    "float32")
  local output = tfa.losses.histogram_hellinger_loss(graph, counts, counts,
    { name = "histogram_hellinger_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram Hellinger loss")
  assert_true(tfa.losses.HistogramHellingerLoss ==
    tfa.losses.histogram_hellinger_loss)
end)

test("histogram_total_variation_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "tv_loss_counts", "float32")
  local output = tfa.losses.histogram_total_variation_loss(graph, counts,
    counts, { name = "histogram_tv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram total-variation loss")
  assert_true(tfa.losses.HistogramTotalVariationLoss ==
    tfa.losses.histogram_total_variation_loss)
end)

test("histogram_overlap_loss is zero for equal histograms", function()
  local graph = tf.Graph.new()
  local counts = tf.constant(graph, { 1, 1 }, "overlap_loss_counts",
    "float32")
  local output = tfa.losses.histogram_overlap_loss(graph, counts, counts,
    { name = "histogram_overlap_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "histogram overlap loss")
  assert_true(tfa.losses.HistogramOverlapLoss ==
    tfa.losses.histogram_overlap_loss)
end)

test("point_distance is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pd_points",
    "float32")
  local output = tfa.metrics.point_distance(graph, points, points,
    { name = "point_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance")
  assert_true(tfa.metrics.PointDistance == tfa.metrics.point_distance)
end)

test("point_accuracy is one for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pa_points",
    "float32")
  local output = tfa.metrics.point_accuracy(graph, points, points, 0.1,
    { name = "point_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point accuracy")
  assert_true(tfa.metrics.PointAccuracy == tfa.metrics.point_accuracy)
end)

test("point_mae is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pmae_points",
    "float32")
  local output = tfa.metrics.point_mae(graph, points, points,
    { name = "point_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point MAE")
  assert_true(tfa.metrics.PointMAE == tfa.metrics.point_mae)
end)

test("point_rmse is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "prmse_points",
    "float32")
  local output = tfa.metrics.point_rmse(graph, points, points,
    { name = "point_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point RMSE")
  assert_true(tfa.metrics.PointRMSE == tfa.metrics.point_rmse)
end)

test("point_outlier_rate is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pout_points",
    "float32")
  local output = tfa.metrics.point_outlier_rate(graph, points, points, 0.1,
    { name = "point_outlier" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point outlier rate")
  assert_true(tfa.metrics.PointOutlierRate == tfa.metrics.point_outlier_rate)
end)

test("point_l1 is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pl1_points",
    "float32")
  local output = tfa.losses.point_l1(graph, points, points, { name = "point_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point L1")
  assert_true(tfa.losses.PointL1 == tfa.losses.point_l1)
end)

test("point_l2 is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pl2_points",
    "float32")
  local output = tfa.losses.point_l2(graph, points, points, { name = "point_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point L2")
  assert_true(tfa.losses.PointL2 == tfa.losses.point_l2)
end)

test("point_distance_loss is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pdistance_points",
    "float32")
  local output = tfa.losses.point_distance_loss(graph, points, points,
    { name = "point_distance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance loss")
  assert_true(tfa.losses.PointDistanceLoss == tfa.losses.point_distance_loss)
end)

test("point_rmse_loss is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "prmse_loss_points",
    "float32")
  local output = tfa.losses.point_rmse_loss(graph, points, points,
    { name = "point_rmse_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point RMSE loss")
  assert_true(tfa.losses.PointRMSELoss == tfa.losses.point_rmse_loss)
end)

test("point_margin_loss is zero for equal points", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "pmargin_points",
    "float32")
  local output = tfa.losses.point_margin_loss(graph, points, points,
    { margin = 1, name = "point_margin" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point margin loss")
  assert_true(tfa.losses.PointMarginLoss == tfa.losses.point_margin_loss)
end)

test("embedding_cosine_similarity is one for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecs_embeddings",
    "float32")
  local output = tfa.metrics.embedding_cosine_similarity(graph, embeddings,
    embeddings, { name = "embedding_cosine" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding cosine similarity")
  assert_true(tfa.metrics.EmbeddingCosineSimilarity ==
    tfa.metrics.embedding_cosine_similarity)
end)

test("embedding_cosine_distance is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecd_embeddings",
    "float32")
  local output = tfa.metrics.embedding_cosine_distance(graph, embeddings,
    embeddings, { name = "embedding_cosine_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding cosine distance")
  assert_true(tfa.metrics.EmbeddingCosineDistance ==
    tfa.metrics.embedding_cosine_distance)
end)

test("embedding_l2_distance is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "el2_embeddings",
    "float32")
  local output = tfa.metrics.embedding_l2_distance(graph, embeddings,
    embeddings, { name = "embedding_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding L2 distance")
  assert_true(tfa.metrics.EmbeddingL2Distance ==
    tfa.metrics.embedding_l2_distance)
end)

test("embedding_centroid_distance measures spread", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ec_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_distance(graph, embeddings,
    { name = "embedding_centroid" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid distance")
  assert_true(tfa.metrics.EmbeddingCentroidDistance ==
    tfa.metrics.embedding_centroid_distance)
end)

test("embedding_pairwise_cosine_mean averages similarities", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epc_embeddings",
    "float32")
  local output = tfa.metrics.embedding_pairwise_cosine_mean(graph, embeddings,
    { name = "embedding_pairwise" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding pairwise cosine mean")
  assert_true(tfa.metrics.EmbeddingPairwiseCosineMean ==
    tfa.metrics.embedding_pairwise_cosine_mean)
end)

test("embedding_cosine_loss is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecl_embeddings",
    "float32")
  local output = tfa.losses.embedding_cosine_loss(graph, embeddings,
    embeddings, { name = "embedding_cosine_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding cosine loss")
  assert_true(tfa.losses.EmbeddingCosineLoss ==
    tfa.losses.embedding_cosine_loss)
end)

test("embedding_l2_loss is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "el2l_embeddings",
    "float32")
  local output = tfa.losses.embedding_l2_loss(graph, embeddings, embeddings,
    { name = "embedding_l2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding L2 loss")
  assert_true(tfa.losses.EmbeddingL2Loss == tfa.losses.embedding_l2_loss)
end)

test("embedding_centroid_loss measures spread", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ec_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_loss(graph, embeddings,
    { name = "embedding_centroid_loss" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "embedding centroid loss")
  assert_true(tfa.losses.EmbeddingCentroidLoss ==
    tfa.losses.embedding_centroid_loss)
end)

test("embedding_pairwise_cosine_loss averages similarities", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epc_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_cosine_loss(graph, embeddings,
    { name = "embedding_pairwise_loss" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding pairwise cosine loss")
  assert_true(tfa.losses.EmbeddingPairwiseCosineLoss ==
    tfa.losses.embedding_pairwise_cosine_loss)
end)

test("embedding_cosine_margin_loss penalizes high similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "emargin_embeddings",
    "float32")
  local output = tfa.losses.embedding_cosine_margin_loss(graph, embeddings,
    embeddings, { margin = 0.5, name = "embedding_margin" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding cosine margin loss")
  assert_true(tfa.losses.EmbeddingCosineMarginLoss ==
    tfa.losses.embedding_cosine_margin_loss)
end)

test("embedding_pairwise_cosine_std measures dispersion", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecstd_embeddings",
    "float32")
  local output = tfa.metrics.embedding_pairwise_cosine_std(graph, embeddings,
    { name = "embedding_cosine_std" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding pairwise cosine std")
  assert_true(tfa.metrics.EmbeddingPairwiseCosineStd ==
    tfa.metrics.embedding_pairwise_cosine_std)
end)

test("embedding_pairwise_cosine_max is one for unit vectors", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecmax_embeddings",
    "float32")
  local output = tfa.metrics.embedding_pairwise_cosine_max(graph, embeddings,
    { name = "embedding_cosine_max" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding pairwise cosine max")
  assert_true(tfa.metrics.EmbeddingPairwiseCosineMax ==
    tfa.metrics.embedding_pairwise_cosine_max)
end)

test("embedding_pairwise_cosine_min is zero for orthogonal vectors", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecmin_embeddings",
    "float32")
  local output = tfa.metrics.embedding_pairwise_cosine_min(graph, embeddings,
    { name = "embedding_cosine_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding pairwise cosine min")
  assert_true(tfa.metrics.EmbeddingPairwiseCosineMin ==
    tfa.metrics.embedding_pairwise_cosine_min)
end)

test("embedding_centroid_norm measures centroid magnitude", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecnorm_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_norm(graph, embeddings,
    { name = "embedding_centroid_norm" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid norm")
  assert_true(tfa.metrics.EmbeddingCentroidNorm ==
    tfa.metrics.embedding_centroid_norm)
end)

test("embedding_variance averages per-dimension variance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "evar_embeddings",
    "float32")
  local output = tfa.metrics.embedding_variance(graph, embeddings,
    { name = "embedding_variance" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "embedding variance")
  assert_true(tfa.metrics.EmbeddingVariance == tfa.metrics.embedding_variance)
end)

test("embedding_pairwise_cosine_std_loss measures dispersion", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecstdl_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_cosine_std_loss(graph,
    embeddings, { name = "embedding_cosine_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding pairwise cosine std loss")
  assert_true(tfa.losses.EmbeddingPairwiseCosineStdLoss ==
    tfa.losses.embedding_pairwise_cosine_std_loss)
end)

test("embedding_pairwise_cosine_max_loss returns maximum similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecmaxl_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_cosine_max_loss(graph,
    embeddings, { name = "embedding_cosine_max_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding pairwise cosine max loss")
  assert_true(tfa.losses.EmbeddingPairwiseCosineMaxLoss ==
    tfa.losses.embedding_pairwise_cosine_max_loss)
end)

test("embedding_centroid_norm_loss squares centroid norm", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecn_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_norm_loss(graph, embeddings,
    { name = "embedding_centroid_norm_loss" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "embedding centroid-norm loss")
  assert_true(tfa.losses.EmbeddingCentroidNormLoss ==
    tfa.losses.embedding_centroid_norm_loss)
end)

test("embedding_centroid_distance_loss measures spread", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecd_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_distance_loss(graph,
    embeddings, { name = "embedding_centroid_distance_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid-distance loss")
  assert_true(tfa.losses.EmbeddingCentroidDistanceLoss ==
    tfa.losses.embedding_centroid_distance_loss)
end)

test("embedding_variance_loss is zero at target variance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "evl_embeddings",
    "float32")
  local output = tfa.losses.embedding_variance_loss(graph, embeddings,
    { target_variance = 0.25, name = "embedding_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding variance loss")
  assert_true(tfa.losses.EmbeddingVarianceLoss ==
    tfa.losses.embedding_variance_loss)
end)

test("embedding_pairwise_cosine_variance measures dispersion", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecvar_embeddings",
    "float32")
  local output = tfa.metrics.embedding_pairwise_cosine_variance(graph,
    embeddings, { name = "embedding_cosine_variance" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "embedding pairwise cosine variance")
  assert_true(tfa.metrics.EmbeddingPairwiseCosineVariance ==
    tfa.metrics.embedding_pairwise_cosine_variance)
end)

test("embedding_centroid_cosine_mean averages centroid similarities", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccm_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_cosine_mean(graph, embeddings,
    { name = "embedding_centroid_mean" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid cosine mean")
  assert_true(tfa.metrics.EmbeddingCentroidCosineMean ==
    tfa.metrics.embedding_centroid_cosine_mean)
end)

test("embedding_centroid_cosine_min returns minimum similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccmin_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_cosine_min(graph, embeddings,
    { name = "embedding_centroid_min" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid cosine min")
  assert_true(tfa.metrics.EmbeddingCentroidCosineMin ==
    tfa.metrics.embedding_centroid_cosine_min)
end)

test("embedding_centroid_cosine_max returns maximum similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccmax_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_cosine_max(graph, embeddings,
    { name = "embedding_centroid_max" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "embedding centroid cosine max")
  assert_true(tfa.metrics.EmbeddingCentroidCosineMax ==
    tfa.metrics.embedding_centroid_cosine_max)
end)

test("embedding_centroid_cosine_std is zero for symmetric embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccstd_embeddings",
    "float32")
  local output = tfa.metrics.embedding_centroid_cosine_std(graph, embeddings,
    { name = "embedding_centroid_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding centroid cosine std")
  assert_true(tfa.metrics.EmbeddingCentroidCosineStd ==
    tfa.metrics.embedding_centroid_cosine_std)
end)

test("embedding_pairwise_cosine_variance_loss measures dispersion", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ecvar_loss_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_cosine_variance_loss(graph,
    embeddings, { name = "embedding_cosine_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "embedding pairwise cosine variance loss")
  assert_true(tfa.losses.EmbeddingPairwiseCosineVarianceLoss ==
    tfa.losses.embedding_pairwise_cosine_variance_loss)
end)

test("embedding_centroid_cosine_mean_loss uses mean similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccml_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_cosine_mean_loss(graph,
    embeddings, { name = "embedding_centroid_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 1 - math.sqrt(0.5), 1e-6, "embedding centroid cosine mean loss")
  assert_true(tfa.losses.EmbeddingCentroidCosineMeanLoss ==
    tfa.losses.embedding_centroid_cosine_mean_loss)
end)

test("embedding_centroid_cosine_min_loss uses minimum similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccminl_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_cosine_min_loss(graph,
    embeddings, { name = "embedding_centroid_min_loss" })
  local value = run(graph, {}, output)
  near(value, 1 - math.sqrt(0.5), 1e-6, "embedding centroid cosine min loss")
  assert_true(tfa.losses.EmbeddingCentroidCosineMinLoss ==
    tfa.losses.embedding_centroid_cosine_min_loss)
end)

test("embedding_centroid_cosine_max_loss uses maximum similarity", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccmaxl_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_cosine_max_loss(graph,
    embeddings, { name = "embedding_centroid_max_loss" })
  local value = run(graph, {}, output)
  near(value, 1 - math.sqrt(0.5), 1e-6, "embedding centroid cosine max loss")
  assert_true(tfa.losses.EmbeddingCentroidCosineMaxLoss ==
    tfa.losses.embedding_centroid_cosine_max_loss)
end)

test("embedding_centroid_cosine_std_loss is zero for symmetric embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eccstdl_embeddings",
    "float32")
  local output = tfa.losses.embedding_centroid_cosine_std_loss(graph,
    embeddings, { name = "embedding_centroid_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding centroid cosine std loss")
  assert_true(tfa.losses.EmbeddingCentroidCosineStdLoss ==
    tfa.losses.embedding_centroid_cosine_std_loss)
end)

test("embedding_alignment is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "ealign_embeddings",
    "float32")
  local output = tfa.metrics.embedding_alignment(graph, embeddings, embeddings,
    { name = "embedding_alignment" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding alignment")
  assert_true(tfa.metrics.EmbeddingAlignment == tfa.metrics.embedding_alignment)
end)

test("embedding_uniformity is finite for clustered embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "euniform_embeddings", "float32")
  local output = tfa.metrics.embedding_uniformity(graph, embeddings,
    { num_embeddings = 4, name = "embedding_uniformity" })
  local value = run(graph, {}, output)
  assert_true(value < 0 and value > -3, "embedding uniformity")
  assert_true(tfa.metrics.EmbeddingUniformity ==
    tfa.metrics.embedding_uniformity)
end)

test("embedding_positive_similarity averages same-label pairs", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "epos_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "epos_labels", "int32")
  local output = tfa.metrics.embedding_positive_similarity(graph, embeddings,
    labels, { num_embeddings = 4, name = "embedding_positive" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding positive similarity")
  assert_true(tfa.metrics.EmbeddingPositiveSimilarity ==
    tfa.metrics.embedding_positive_similarity)
end)

test("embedding_negative_similarity averages different-label pairs", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "eneg_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "eneg_labels", "int32")
  local output = tfa.metrics.embedding_negative_similarity(graph, embeddings,
    labels, { num_embeddings = 4, name = "embedding_negative" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding negative similarity")
  assert_true(tfa.metrics.EmbeddingNegativeSimilarity ==
    tfa.metrics.embedding_negative_similarity)
end)

test("embedding_similarity_gap is positive minus negative", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "egap_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "egap_labels", "int32")
  local output = tfa.metrics.embedding_similarity_gap(graph, embeddings,
    labels, { num_embeddings = 4, name = "embedding_gap" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding similarity gap")
  assert_true(tfa.metrics.EmbeddingSimilarityGap ==
    tfa.metrics.embedding_similarity_gap)
end)

test("embedding_alignment_loss is zero for equal embeddings", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "eal_embeddings",
    "float32")
  local output = tfa.losses.embedding_alignment_loss(graph, embeddings,
    embeddings, { name = "embedding_alignment_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding alignment loss")
  assert_true(tfa.losses.EmbeddingAlignmentLoss ==
    tfa.losses.embedding_alignment_loss)
end)

test("embedding_uniformity_loss measures off-diagonal kernel", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "eul_embeddings", "float32")
  local output = tfa.losses.embedding_uniformity_loss(graph, embeddings,
    { num_embeddings = 4, name = "embedding_uniformity_loss" })
  local value = run(graph, {}, output)
  near(value, (4 + 8 * math.exp(-4)) / 12, 1e-6, "embedding uniformity loss")
  assert_true(tfa.losses.EmbeddingUniformityLoss ==
    tfa.losses.embedding_uniformity_loss)
end)

test("embedding_positive_similarity_loss is zero for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "epsl_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "epsl_labels", "int32")
  local output = tfa.losses.embedding_positive_similarity_loss(graph,
    embeddings, labels, { num_embeddings = 4,
      name = "embedding_positive_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding positive-similarity loss")
  assert_true(tfa.losses.EmbeddingPositiveSimilarityLoss ==
    tfa.losses.embedding_positive_similarity_loss)
end)

test("embedding_negative_similarity_loss is zero for orthogonal clusters", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "ensl_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ensl_labels", "int32")
  local output = tfa.losses.embedding_negative_similarity_loss(graph,
    embeddings, labels, { num_embeddings = 4,
      name = "embedding_negative_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding negative-similarity loss")
  assert_true(tfa.losses.EmbeddingNegativeSimilarityLoss ==
    tfa.losses.embedding_negative_similarity_loss)
end)

test("embedding_similarity_gap_loss is zero above margin", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "egl_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "egl_labels", "int32")
  local output = tfa.losses.embedding_similarity_gap_loss(graph, embeddings,
    labels, { num_embeddings = 4, margin = 1, name = "embedding_gap_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding similarity-gap loss")
  assert_true(tfa.losses.EmbeddingSimilarityGapLoss ==
    tfa.losses.embedding_similarity_gap_loss)
end)

test("embedding_retrieval_precision_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "epr_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "epr_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_precision_at_k(graph,
    embeddings, labels, { num_embeddings = 4, k = 1, name = "retrieval_precision" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval precision@k")
  assert_true(tfa.metrics.EmbeddingRetrievalPrecisionAtK ==
    tfa.metrics.embedding_retrieval_precision_at_k)
end)

test("embedding_retrieval_recall_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "err_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "err_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_recall_at_k(graph,
    embeddings, labels, { num_embeddings = 4, k = 1, name = "retrieval_recall" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval recall@k")
  assert_true(tfa.metrics.EmbeddingRetrievalRecallAtK ==
    tfa.metrics.embedding_retrieval_recall_at_k)
end)

test("embedding_retrieval_mrr is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "emrr_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "emrr_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_mrr(graph, embeddings, labels,
    { num_embeddings = 4, name = "retrieval_mrr" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval MRR")
  assert_true(tfa.metrics.EmbeddingRetrievalMRR ==
    tfa.metrics.embedding_retrieval_mrr)
end)

test("embedding_retrieval_map is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "emap_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "emap_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_map(graph, embeddings, labels,
    { num_embeddings = 4, name = "retrieval_map" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval MAP")
  assert_true(tfa.metrics.EmbeddingRetrievalMAP ==
    tfa.metrics.embedding_retrieval_map)
end)

test("embedding_retrieval_accuracy is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "eacc_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "eacc_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_accuracy(graph, embeddings,
    labels, { num_embeddings = 4, name = "retrieval_accuracy" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval accuracy")
  assert_true(tfa.metrics.EmbeddingRetrievalAccuracy ==
    tfa.metrics.embedding_retrieval_accuracy)
end)

test("embedding_retrieval_hit_rate_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "ehr_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ehr_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_hit_rate_at_k(graph,
    embeddings, labels, { num_embeddings = 4, k = 1, name = "retrieval_hit" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval hit rate@k")
  assert_true(tfa.metrics.EmbeddingRetrievalHitRateAtK ==
    tfa.metrics.embedding_retrieval_hit_rate_at_k)
end)

test("embedding_retrieval_f1_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "ef1_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ef1_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_f1_at_k(graph, embeddings,
    labels, { num_embeddings = 4, k = 1, name = "retrieval_f1" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval F1@k")
  assert_true(tfa.metrics.EmbeddingRetrievalF1AtK ==
    tfa.metrics.embedding_retrieval_f1_at_k)
end)

test("embedding_retrieval_mrr_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "emrrk_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "emrrk_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_mrr_at_k(graph, embeddings,
    labels, { num_embeddings = 4, k = 1, name = "retrieval_mrr_k" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval MRR@k")
  assert_true(tfa.metrics.EmbeddingRetrievalMRRAtK ==
    tfa.metrics.embedding_retrieval_mrr_at_k)
end)

test("embedding_retrieval_ndcg_at_k is one for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "endcg_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "endcg_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_ndcg_at_k(graph, embeddings,
    labels, { num_embeddings = 4, k = 1, name = "retrieval_ndcg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "embedding retrieval NDCG@k")
  assert_true(tfa.metrics.EmbeddingRetrievalNDCGAtK ==
    tfa.metrics.embedding_retrieval_ndcg_at_k)
end)

test("embedding_retrieval_mean_rank is zero for clustered labels", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0.9, 0.1 }, { 0, 1 },
    { 0.1, 0.9 } }, "emrank_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "emrank_labels", "int32")
  local output = tfa.metrics.embedding_retrieval_mean_rank(graph, embeddings,
    labels, { num_embeddings = 4, name = "retrieval_mean_rank" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding retrieval mean rank")
  assert_true(tfa.metrics.EmbeddingRetrievalMeanRank ==
    tfa.metrics.embedding_retrieval_mean_rank)
end)

test("embedding_retrieval_infonce_loss matches multi-positive formula", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "erec_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "erec_labels", "int32")
  local output = tfa.losses.embedding_retrieval_infonce_loss(graph,
    embeddings, labels, { num_embeddings = 4,
      name = "retrieval_infonce_loss" })
  local value = run(graph, {}, output)
  near(value, -math.log(math.exp(1) / (math.exp(1) + 2)), 1e-5,
    "embedding retrieval InfoNCE loss")
  assert_true(tfa.losses.EmbeddingRetrievalInfoNCELoss ==
    tfa.losses.embedding_retrieval_infonce_loss)
end)

test("embedding_retrieval_margin_loss is zero for separated clusters", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "erm_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "erm_labels", "int32")
  local output = tfa.losses.embedding_retrieval_margin_loss(graph,
    embeddings, labels, { num_embeddings = 4, margin = 0.5,
      name = "retrieval_margin_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding retrieval margin loss")
  assert_true(tfa.losses.EmbeddingRetrievalMarginLoss ==
    tfa.losses.embedding_retrieval_margin_loss)
end)

test("embedding_retrieval_triplet_loss is zero for separated clusters", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "ert_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ert_labels", "int32")
  local output = tfa.losses.embedding_retrieval_triplet_loss(graph,
    embeddings, labels, { num_embeddings = 4, margin = 0.5,
      name = "retrieval_triplet_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding retrieval triplet loss")
  assert_true(tfa.losses.EmbeddingRetrievalTripletLoss ==
    tfa.losses.embedding_retrieval_triplet_loss)
end)

test("embedding_retrieval_binary_loss is zero for separated clusters", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "erb_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "erb_labels", "int32")
  local output = tfa.losses.embedding_retrieval_binary_loss(graph,
    embeddings, labels, { num_embeddings = 4,
      name = "retrieval_binary_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding retrieval binary loss")
  assert_true(tfa.losses.EmbeddingRetrievalBinaryLoss ==
    tfa.losses.embedding_retrieval_binary_loss)
end)

test("embedding_retrieval_separation_loss is zero for separated clusters", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 1, 0 }, { 0, 1 },
    { 0, 1 } }, "ers_embeddings", "float32")
  local labels = tf.constant(graph, { 0, 0, 1, 1 }, "ers_labels", "int32")
  local output = tfa.losses.embedding_retrieval_separation_loss(graph,
    embeddings, labels, { num_embeddings = 4,
      name = "retrieval_separation_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding retrieval separation loss")
  assert_true(tfa.losses.EmbeddingRetrievalSeparationLoss ==
    tfa.losses.embedding_retrieval_separation_loss)
end)

test("embedding_pairwise_distance_mean measures average distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epd_mean",
    "float32")
  local output = tfa.metrics.embedding_pairwise_distance_mean(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_mean" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance mean")
  assert_true(tfa.metrics.EmbeddingPairwiseDistanceMean ==
    tfa.metrics.embedding_pairwise_distance_mean)
end)

test("embedding_pairwise_distance_variance is zero for equal distances", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epd_var",
    "float32")
  local output = tfa.metrics.embedding_pairwise_distance_variance(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding pairwise distance variance")
  assert_true(tfa.metrics.EmbeddingPairwiseDistanceVariance ==
    tfa.metrics.embedding_pairwise_distance_variance)
end)

test("embedding_pairwise_distance_std is zero for equal distances", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epd_std",
    "float32")
  local output = tfa.metrics.embedding_pairwise_distance_std(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding pairwise distance std")
  assert_true(tfa.metrics.EmbeddingPairwiseDistanceStd ==
    tfa.metrics.embedding_pairwise_distance_std)
end)

test("embedding_pairwise_distance_max returns maximum distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epd_max",
    "float32")
  local output = tfa.metrics.embedding_pairwise_distance_max(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_max" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance max")
  assert_true(tfa.metrics.EmbeddingPairwiseDistanceMax ==
    tfa.metrics.embedding_pairwise_distance_max)
end)

test("embedding_pairwise_distance_min returns minimum distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epd_min",
    "float32")
  local output = tfa.metrics.embedding_pairwise_distance_min(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_min" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance min")
  assert_true(tfa.metrics.EmbeddingPairwiseDistanceMin ==
    tfa.metrics.embedding_pairwise_distance_min)
end)

test("embedding_pairwise_distance_mean_loss measures average distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epdm_l_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_distance_mean_loss(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_mean_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance mean loss")
  assert_true(tfa.losses.EmbeddingPairwiseDistanceMeanLoss ==
    tfa.losses.embedding_pairwise_distance_mean_loss)
end)

test("embedding_pairwise_distance_variance_loss is zero for equal distances", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epdv_l_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_distance_variance_loss(graph,
    embeddings, { num_embeddings = 2,
      name = "embedding_distance_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding pairwise distance variance loss")
  assert_true(tfa.losses.EmbeddingPairwiseDistanceVarianceLoss ==
    tfa.losses.embedding_pairwise_distance_variance_loss)
end)

test("embedding_pairwise_distance_std_loss is zero for equal distances", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epds_l_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_distance_std_loss(graph,
    embeddings, { num_embeddings = 2,
      name = "embedding_distance_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "embedding pairwise distance std loss")
  assert_true(tfa.losses.EmbeddingPairwiseDistanceStdLoss ==
    tfa.losses.embedding_pairwise_distance_std_loss)
end)

test("embedding_pairwise_distance_max_loss returns maximum distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epdmax_l_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_distance_max_loss(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_max_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance max loss")
  assert_true(tfa.losses.EmbeddingPairwiseDistanceMaxLoss ==
    tfa.losses.embedding_pairwise_distance_max_loss)
end)

test("embedding_pairwise_distance_min_loss returns minimum distance", function()
  local graph = tf.Graph.new()
  local embeddings = tf.constant(graph, { { 1, 0 }, { 0, 1 } }, "epdmin_l_embeddings",
    "float32")
  local output = tfa.losses.embedding_pairwise_distance_min_loss(graph,
    embeddings, { num_embeddings = 2, name = "embedding_distance_min_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "embedding pairwise distance min loss")
  assert_true(tfa.losses.EmbeddingPairwiseDistanceMinLoss ==
    tfa.losses.embedding_pairwise_distance_min_loss)
end)

test("curve_length sums segment lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "curve_length_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "curve_length_y", "float32")
  local output = tfa.metrics.curve_length(graph, x, y,
    { length = 3, name = "curve_length" })
  local value = run(graph, {}, output)
  near(value, 2 * math.sqrt(2), 1e-6, "curve length")
  assert_true(tfa.metrics.CurveLength == tfa.metrics.curve_length)
end)

test("curve_auc integrates trapezoids", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "curve_auc_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "curve_auc_y", "float32")
  local output = tfa.metrics.curve_auc(graph, x, y,
    { length = 3, name = "curve_auc" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve AUC")
  assert_true(tfa.metrics.CurveAUC == tfa.metrics.curve_auc)
end)

test("curve_gradient_mean averages slopes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "curve_gm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "curve_gm_y", "float32")
  local output = tfa.metrics.curve_gradient_mean(graph, x, y,
    { length = 3, name = "curve_gradient_mean" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve gradient mean")
  assert_true(tfa.metrics.CurveGradientMean == tfa.metrics.curve_gradient_mean)
end)

test("curve_gradient_std is zero for constant slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "curve_gs_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "curve_gs_y", "float32")
  local output = tfa.metrics.curve_gradient_std(graph, x, y,
    { length = 3, name = "curve_gradient_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve gradient std")
  assert_true(tfa.metrics.CurveGradientStd == tfa.metrics.curve_gradient_std)
end)

test("curve_monotonicity is one for nondecreasing curve", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "curve_mono_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "curve_mono_y", "float32")
  local output = tfa.metrics.curve_monotonicity(graph, x, y,
    { length = 3, name = "curve_monotonicity" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve monotonicity")
  assert_true(tfa.metrics.CurveMonotonicity == tfa.metrics.curve_monotonicity)
end)

test("curve_slope_max returns maximum segment slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cslope_max_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cslope_max_y", "float32")
  local output = tfa.metrics.curve_slope_max(graph, x, y,
    { length = 3, name = "curve_slope_max" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve slope max")
  assert_true(tfa.metrics.CurveSlopeMax == tfa.metrics.curve_slope_max)
end)

test("curve_slope_min returns minimum segment slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cslope_min_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cslope_min_y", "float32")
  local output = tfa.metrics.curve_slope_min(graph, x, y,
    { length = 3, name = "curve_slope_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve slope min")
  assert_true(tfa.metrics.CurveSlopeMin == tfa.metrics.curve_slope_min)
end)

test("curve_slope_variance is zero for constant slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cslope_var_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cslope_var_y", "float32")
  local output = tfa.metrics.curve_slope_variance(graph, x, y,
    { length = 3, name = "curve_slope_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope variance")
  assert_true(tfa.metrics.CurveSlopeVariance ==
    tfa.metrics.curve_slope_variance)
end)

test("curve_curvature_mean is zero for straight curve", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccurv_mean_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccurv_mean_y", "float32")
  local output = tfa.metrics.curve_curvature_mean(graph, x, y,
    { length = 3, name = "curve_curvature_mean" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature mean")
  assert_true(tfa.metrics.CurveCurvatureMean ==
    tfa.metrics.curve_curvature_mean)
end)

test("curve_curvature_max is zero for straight curve", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccurv_max_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccurv_max_y", "float32")
  local output = tfa.metrics.curve_curvature_max(graph, x, y,
    { length = 3, name = "curve_curvature_max" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature max")
  assert_true(tfa.metrics.CurveCurvatureMax == tfa.metrics.curve_curvature_max)
end)

test("curve_curvature_std is zero for straight curve", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccurv_std_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccurv_std_y", "float32")
  local output = tfa.metrics.curve_curvature_std(graph, x, y,
    { length = 3, name = "curve_curvature_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature std")
  assert_true(tfa.metrics.CurveCurvatureStd == tfa.metrics.curve_curvature_std)
end)

test("curve_chord_length measures endpoint distance", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cchord_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cchord_y", "float32")
  local output = tfa.metrics.curve_chord_length(graph, x, y,
    { length = 3, name = "curve_chord_length" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(8), 1e-6, "curve chord length")
  assert_true(tfa.metrics.CurveChordLength == tfa.metrics.curve_chord_length)
end)

test("curve_straightness is one for straight curve", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cstraight_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cstraight_y", "float32")
  local output = tfa.metrics.curve_straightness(graph, x, y,
    { length = 3, name = "curve_straightness" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve straightness")
  assert_true(tfa.metrics.CurveStraightness == tfa.metrics.curve_straightness)
end)

test("curve_vertical_range measures max minus min", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "crange_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "crange_y", "float32")
  local output = tfa.metrics.curve_vertical_range(graph, x, y,
    { length = 3, name = "curve_vertical_range" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve vertical range")
  assert_true(tfa.metrics.CurveVerticalRange ==
    tfa.metrics.curve_vertical_range)
end)

test("curve_absolute_slope_max measures largest absolute slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "caslope_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "caslope_y", "float32")
  local output = tfa.metrics.curve_absolute_slope_max(graph, x, y,
    { length = 3, name = "curve_absolute_slope_max" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve absolute slope max")
  assert_true(tfa.metrics.CurveAbsoluteSlopeMax ==
    tfa.metrics.curve_absolute_slope_max)
end)

test("curve_l1_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "cl1_curve", "float32")
  local output = tfa.losses.curve_l1_loss(graph, curve, curve,
    { name = "curve_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve L1 loss")
  assert_true(tfa.losses.CurveL1Loss == tfa.losses.curve_l1_loss)
end)

test("curve_l2_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "cl2_curve", "float32")
  local output = tfa.losses.curve_l2_loss(graph, curve, curve,
    { name = "curve_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve L2 loss")
  assert_true(tfa.losses.CurveL2Loss == tfa.losses.curve_l2_loss)
end)

test("curve_rmse_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "crmse_curve", "float32")
  local output = tfa.losses.curve_rmse_loss(graph, curve, curve,
    { name = "curve_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve RMSE loss")
  assert_true(tfa.losses.CurveRMSELoss == tfa.losses.curve_rmse_loss)
end)

test("curve_max_error is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "cmax_curve", "float32")
  local output = tfa.losses.curve_max_error(graph, curve, curve,
    { name = "curve_max_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve max error")
  assert_true(tfa.losses.CurveMaxError == tfa.losses.curve_max_error)
end)

test("curve_area_error is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "carea_x", "float32")
  local curve = tf.constant(graph, { 0, 1, 2 }, "carea_curve", "float32")
  local output = tfa.losses.curve_area_error(graph, x, curve, curve,
    { length = 3, name = "curve_area_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve area error")
  assert_true(tfa.losses.CurveAreaError == tfa.losses.curve_area_error)
end)

test("curve_slope_l1_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csl1_y", "float32")
  local output = tfa.losses.curve_slope_l1_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope L1 loss")
  assert_true(tfa.losses.CurveSlopeL1Loss == tfa.losses.curve_slope_l1_loss)
end)

test("curve_slope_l2_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csl2_y", "float32")
  local output = tfa.losses.curve_slope_l2_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_l2" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope L2 loss")
  assert_true(tfa.losses.CurveSlopeL2Loss == tfa.losses.curve_slope_l2_loss)
end)

test("curve_slope_rmse_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csr_y", "float32")
  local output = tfa.losses.curve_slope_rmse_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope RMSE loss")
  assert_true(tfa.losses.CurveSlopeRMSELoss ==
    tfa.losses.curve_slope_rmse_loss)
end)

test("curve_slope_cosine_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csc_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csc_y", "float32")
  local output = tfa.losses.curve_slope_cosine_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_cosine" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope cosine loss")
  assert_true(tfa.losses.CurveSlopeCosineLoss ==
    tfa.losses.curve_slope_cosine_loss)
end)

test("curve_curvature_l1_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccurv_l1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccurv_l1_y", "float32")
  local output = tfa.losses.curve_curvature_l1_loss(graph, x, y, y,
    { length = 3, name = "curve_curvature_l1" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature L1 loss")
  assert_true(tfa.losses.CurveCurvatureL1Loss ==
    tfa.losses.curve_curvature_l1_loss)
end)

test("vector_l1_norm sums absolute values", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl1_vector", "float32")
  local output = tfa.metrics.vector_l1_norm(graph, vector,
    { name = "vector_l1" })
  local value = run(graph, {}, output)
  near(value, 7, 1e-6, "vector L1 norm")
  assert_true(tfa.metrics.VectorL1Norm == tfa.metrics.vector_l1_norm)
end)

test("vector_l2_norm computes Euclidean norm", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl2_vector", "float32")
  local output = tfa.metrics.vector_l2_norm(graph, vector,
    { name = "vector_l2" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "vector L2 norm")
  assert_true(tfa.metrics.VectorL2Norm == tfa.metrics.vector_l2_norm)
end)

test("vector_linf_norm returns maximum absolute value", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vlinf_vector", "float32")
  local output = tfa.metrics.vector_linf_norm(graph, vector,
    { name = "vector_linf" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "vector L-infinity norm")
  assert_true(tfa.metrics.VectorLinfNorm == tfa.metrics.vector_linf_norm)
end)

test("vector_cosine_similarity is one for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vcos_vector", "float32")
  local output = tfa.metrics.vector_cosine_similarity(graph, vector, vector,
    { name = "vector_cosine" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector cosine similarity")
  assert_true(tfa.metrics.VectorCosineSimilarity ==
    tfa.metrics.vector_cosine_similarity)
end)

test("vector_cosine_distance is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vcosd_vector", "float32")
  local output = tfa.metrics.vector_cosine_distance(graph, vector, vector,
    { name = "vector_cosine_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector cosine distance")
  assert_true(tfa.metrics.VectorCosineDistance ==
    tfa.metrics.vector_cosine_distance)
end)

test("vector_l1_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl1l_vector", "float32")
  local output = tfa.losses.vector_l1_loss(graph, vector, vector,
    { name = "vector_l1_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector L1 loss")
  assert_true(tfa.losses.VectorL1Loss == tfa.losses.vector_l1_loss)
end)

test("vector_l2_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl2l_vector", "float32")
  local output = tfa.losses.vector_l2_loss(graph, vector, vector,
    { name = "vector_l2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector L2 loss")
  assert_true(tfa.losses.VectorL2Loss == tfa.losses.vector_l2_loss)
end)

test("vector_rmse_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vrmse_vector", "float32")
  local output = tfa.losses.vector_rmse_loss(graph, vector, vector,
    { name = "vector_rmse_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector RMSE loss")
  assert_true(tfa.losses.VectorRMSELoss == tfa.losses.vector_rmse_loss)
end)

test("vector_max_error is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmax_vector", "float32")
  local output = tfa.losses.vector_max_error(graph, vector, vector,
    { name = "vector_max_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector max error")
  assert_true(tfa.losses.VectorMaxError == tfa.losses.vector_max_error)
end)

test("vector_cosine_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vcosl_vector", "float32")
  local output = tfa.losses.vector_cosine_loss(graph, vector, vector,
    { name = "vector_cosine_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector cosine loss")
  assert_true(tfa.losses.VectorCosineLoss == tfa.losses.vector_cosine_loss)
end)

test("vector_angle is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vangle_vector", "float32")
  local output = tfa.metrics.vector_angle(graph, vector, vector,
    { name = "vector_angle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector angle")
  assert_true(tfa.metrics.VectorAngle == tfa.metrics.vector_angle)
end)

test("vector_l1_distance is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl1d_vector", "float32")
  local output = tfa.metrics.vector_l1_distance(graph, vector, vector,
    { name = "vector_l1_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector L1 distance")
  assert_true(tfa.metrics.VectorL1Distance == tfa.metrics.vector_l1_distance)
end)

test("vector_l2_distance is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl2d_vector", "float32")
  local output = tfa.metrics.vector_l2_distance(graph, vector, vector,
    { name = "vector_l2_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector L2 distance")
  assert_true(tfa.metrics.VectorL2Distance == tfa.metrics.vector_l2_distance)
end)

test("vector_linf_distance is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vlinfd_vector", "float32")
  local output = tfa.metrics.vector_linf_distance(graph, vector, vector,
    { name = "vector_linf_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector L-infinity distance")
  assert_true(tfa.metrics.VectorLinfDistance ==
    tfa.metrics.vector_linf_distance)
end)

test("vector_relative_error is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vrel_vector", "float32")
  local output = tfa.metrics.vector_relative_error(graph, vector, vector,
    { name = "vector_relative_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector relative error")
  assert_true(tfa.metrics.VectorRelativeError ==
    tfa.metrics.vector_relative_error)
end)

test("matrix_frobenius_norm computes Euclidean matrix norm", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mfrob_matrix",
    "float32")
  local output = tfa.metrics.matrix_frobenius_norm(graph, matrix,
    { name = "matrix_frobenius" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(30), 1e-6, "matrix Frobenius norm")
  assert_true(tfa.metrics.MatrixFrobeniusNorm ==
    tfa.metrics.matrix_frobenius_norm)
end)

test("matrix_entrywise_mean averages entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmean_matrix",
    "float32")
  local output = tfa.metrics.matrix_entrywise_mean(graph, matrix,
    { name = "matrix_entrywise_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "matrix entrywise mean")
  assert_true(tfa.metrics.MatrixEntrywiseMean ==
    tfa.metrics.matrix_entrywise_mean)
end)

test("matrix_entrywise_std computes entry standard deviation", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mstd_matrix",
    "float32")
  local output = tfa.metrics.matrix_entrywise_std(graph, matrix,
    { name = "matrix_entrywise_std" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "matrix entrywise std")
  assert_true(tfa.metrics.MatrixEntrywiseStd ==
    tfa.metrics.matrix_entrywise_std)
end)

test("matrix_max_abs returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmax_matrix",
    "float32")
  local output = tfa.metrics.matrix_max_abs(graph, matrix,
    { name = "matrix_max_abs" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix max abs")
  assert_true(tfa.metrics.MatrixMaxAbs == tfa.metrics.matrix_max_abs)
end)

test("matrix_trace sums diagonal entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mtrace_matrix",
    "float32")
  local output = tfa.metrics.matrix_trace(graph, matrix,
    { size = 2, name = "matrix_trace" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "matrix trace")
  assert_true(tfa.metrics.MatrixTrace == tfa.metrics.matrix_trace)
end)

test("matrix_l1_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "ml1_matrix",
    "float32")
  local output = tfa.losses.matrix_l1_loss(graph, matrix, matrix,
    { name = "matrix_l1_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix L1 loss")
  assert_true(tfa.losses.MatrixL1Loss == tfa.losses.matrix_l1_loss)
end)

test("matrix_l2_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "ml2_matrix",
    "float32")
  local output = tfa.losses.matrix_l2_loss(graph, matrix, matrix,
    { name = "matrix_l2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix L2 loss")
  assert_true(tfa.losses.MatrixL2Loss == tfa.losses.matrix_l2_loss)
end)

test("matrix_frobenius_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mf_matrix",
    "float32")
  local output = tfa.losses.matrix_frobenius_loss(graph, matrix, matrix,
    { name = "matrix_frobenius_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix Frobenius loss")
  assert_true(tfa.losses.MatrixFrobeniusLoss ==
    tfa.losses.matrix_frobenius_loss)
end)

test("matrix_max_error is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmax_matrix_loss",
    "float32")
  local output = tfa.losses.matrix_max_error(graph, matrix, matrix,
    { name = "matrix_max_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix max error")
  assert_true(tfa.losses.MatrixMaxError == tfa.losses.matrix_max_error)
end)

test("matrix_cosine_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mcos_matrix",
    "float32")
  local output = tfa.losses.matrix_cosine_loss(graph, matrix, matrix,
    { name = "matrix_cosine_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix cosine loss")
  assert_true(tfa.losses.MatrixCosineLoss == tfa.losses.matrix_cosine_loss)
end)

test("matrix_l1_distance is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "ml1d_matrix",
    "float32")
  local output = tfa.metrics.matrix_l1_distance(graph, matrix, matrix,
    { name = "matrix_l1_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix L1 distance")
  assert_true(tfa.metrics.MatrixL1Distance == tfa.metrics.matrix_l1_distance)
end)

test("matrix_l2_distance is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "ml2d_matrix",
    "float32")
  local output = tfa.metrics.matrix_l2_distance(graph, matrix, matrix,
    { name = "matrix_l2_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix L2 distance")
  assert_true(tfa.metrics.MatrixL2Distance == tfa.metrics.matrix_l2_distance)
end)

test("matrix_frobenius_distance is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mfd_matrix",
    "float32")
  local output = tfa.metrics.matrix_frobenius_distance(graph, matrix, matrix,
    { name = "matrix_frobenius_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix Frobenius distance")
  assert_true(tfa.metrics.MatrixFrobeniusDistance ==
    tfa.metrics.matrix_frobenius_distance)
end)

test("matrix_relative_error is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mre_matrix",
    "float32")
  local output = tfa.metrics.matrix_relative_error(graph, matrix, matrix,
    { name = "matrix_relative_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix relative error")
  assert_true(tfa.metrics.MatrixRelativeError ==
    tfa.metrics.matrix_relative_error)
end)

test("matrix_cosine_similarity is one for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mcossim_matrix",
    "float32")
  local output = tfa.metrics.matrix_cosine_similarity(graph, matrix, matrix,
    { name = "matrix_cosine_similarity" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix cosine similarity")
  assert_true(tfa.metrics.MatrixCosineSimilarity ==
    tfa.metrics.matrix_cosine_similarity)
end)

test("matrix_diagonal_mean averages diagonal", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mdm_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_mean(graph, matrix,
    { size = 2, name = "matrix_diagonal_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "matrix diagonal mean")
  assert_true(tfa.metrics.MatrixDiagonalMean ==
    tfa.metrics.matrix_diagonal_mean)
end)

test("matrix_off_diagonal_mean averages off-diagonal", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mom_matrix",
    "float32")
  local output = tfa.metrics.matrix_off_diagonal_mean(graph, matrix,
    { size = 2, name = "matrix_off_diagonal_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "matrix off-diagonal mean")
  assert_true(tfa.metrics.MatrixOffDiagonalMean ==
    tfa.metrics.matrix_off_diagonal_mean)
end)

test("matrix_symmetry_error measures asymmetry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "msym_matrix",
    "float32")
  local output = tfa.metrics.matrix_symmetry_error(graph, matrix,
    { name = "matrix_symmetry_error" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "matrix symmetry error")
  assert_true(tfa.metrics.MatrixSymmetryError ==
    tfa.metrics.matrix_symmetry_error)
end)

test("matrix_positive_ratio counts positive entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mpos_matrix",
    "float32")
  local output = tfa.metrics.matrix_positive_ratio(graph, matrix,
    { name = "matrix_positive_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix positive ratio")
  assert_true(tfa.metrics.MatrixPositiveRatio ==
    tfa.metrics.matrix_positive_ratio)
end)

test("matrix_negative_ratio counts negative entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mneg_matrix",
    "float32")
  local output = tfa.metrics.matrix_negative_ratio(graph, matrix,
    { name = "matrix_negative_ratio" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix negative ratio")
  assert_true(tfa.metrics.MatrixNegativeRatio ==
    tfa.metrics.matrix_negative_ratio)
end)

test("matrix_diagonal_std measures diagonal spread", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mds_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_std(graph, matrix,
    { size = 2, name = "matrix_diagonal_std" })
  local value = run(graph, {}, output)
  near(value, 1.5, 1e-6, "matrix diagonal std")
  assert_true(tfa.metrics.MatrixDiagonalStd ==
    tfa.metrics.matrix_diagonal_std)
end)

test("matrix_diagonal_max returns largest diagonal entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mdmax_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_max(graph, matrix,
    { size = 2, name = "matrix_diagonal_max" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix diagonal max")
  assert_true(tfa.metrics.MatrixDiagonalMax ==
    tfa.metrics.matrix_diagonal_max)
end)

test("matrix_diagonal_min returns smallest diagonal entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mdmin_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_min(graph, matrix,
    { size = 2, name = "matrix_diagonal_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix diagonal min")
  assert_true(tfa.metrics.MatrixDiagonalMin ==
    tfa.metrics.matrix_diagonal_min)
end)

test("matrix_off_diagonal_std measures off-diagonal spread", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mods_matrix",
    "float32")
  local output = tfa.metrics.matrix_off_diagonal_std(graph, matrix,
    { size = 2, name = "matrix_off_diagonal_std" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "matrix off-diagonal std")
  assert_true(tfa.metrics.MatrixOffDiagonalStd ==
    tfa.metrics.matrix_off_diagonal_std)
end)

test("matrix_absolute_mean averages absolute entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mabs_matrix",
    "float32")
  local output = tfa.metrics.matrix_absolute_mean(graph, matrix,
    { name = "matrix_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "matrix absolute mean")
  assert_true(tfa.metrics.MatrixAbsoluteMean ==
    tfa.metrics.matrix_absolute_mean)
end)

test("matrix_symmetry_loss is zero for symmetric matrix", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "msym_loss_matrix",
    "float32")
  local output = tfa.losses.matrix_symmetry_loss(graph, matrix,
    { name = "matrix_symmetry_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix symmetry loss")
  assert_true(tfa.losses.MatrixSymmetryLoss ==
    tfa.losses.matrix_symmetry_loss)
end)

test("matrix_diagonal_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "mdl_matrix",
    "float32")
  local output = tfa.losses.matrix_diagonal_loss(graph, matrix, matrix,
    { size = 2, name = "matrix_diagonal_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix diagonal loss")
  assert_true(tfa.losses.MatrixDiagonalLoss ==
    tfa.losses.matrix_diagonal_loss)
end)

test("matrix_off_diagonal_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "modl_matrix",
    "float32")
  local output = tfa.losses.matrix_off_diagonal_loss(graph, matrix, matrix,
    { size = 2, name = "matrix_off_diagonal_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix off-diagonal loss")
  assert_true(tfa.losses.MatrixOffDiagonalLoss ==
    tfa.losses.matrix_off_diagonal_loss)
end)

test("matrix_l1_regularization_loss averages absolute entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "ml1reg_matrix",
    "float32")
  local output = tfa.losses.matrix_l1_regularization_loss(graph, matrix,
    { name = "matrix_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 2.25, 1e-6, "matrix L1 regularization")
  assert_true(tfa.losses.MatrixL1RegularizationLoss ==
    tfa.losses.matrix_l1_regularization_loss)
end)

test("matrix_frobenius_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "mfreg_matrix",
    "float32")
  local output = tfa.losses.matrix_frobenius_regularization_loss(graph,
    matrix, { name = "matrix_frobenius_reg" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "matrix Frobenius regularization")
  assert_true(tfa.losses.MatrixFrobeniusRegularizationLoss ==
    tfa.losses.matrix_frobenius_regularization_loss)
end)

test("matrix_diagonal_variance measures diagonal spread", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mdv_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_variance(graph, matrix,
    { size = 2, name = "matrix_diagonal_variance" })
  local value = run(graph, {}, output)
  near(value, 2.25, 1e-6, "matrix diagonal variance")
  assert_true(tfa.metrics.MatrixDiagonalVariance ==
    tfa.metrics.matrix_diagonal_variance)
end)

test("matrix_diagonal_range measures diagonal span", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mdr_matrix",
    "float32")
  local output = tfa.metrics.matrix_diagonal_range(graph, matrix,
    { size = 2, name = "matrix_diagonal_range" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "matrix diagonal range")
  assert_true(tfa.metrics.MatrixDiagonalRange ==
    tfa.metrics.matrix_diagonal_range)
end)

test("matrix_off_diagonal_max returns largest off-diagonal entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "modmax_matrix",
    "float32")
  local output = tfa.metrics.matrix_off_diagonal_max(graph, matrix,
    { size = 2, name = "matrix_off_diagonal_max" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "matrix off-diagonal max")
  assert_true(tfa.metrics.MatrixOffDiagonalMax ==
    tfa.metrics.matrix_off_diagonal_max)
end)

test("matrix_off_diagonal_min returns smallest off-diagonal entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "modmin_matrix",
    "float32")
  local output = tfa.metrics.matrix_off_diagonal_min(graph, matrix,
    { size = 2, name = "matrix_off_diagonal_min" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "matrix off-diagonal min")
  assert_true(tfa.metrics.MatrixOffDiagonalMin ==
    tfa.metrics.matrix_off_diagonal_min)
end)

test("matrix_off_diagonal_range measures off-diagonal span", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "modr_matrix",
    "float32")
  local output = tfa.metrics.matrix_off_diagonal_range(graph, matrix,
    { size = 2, name = "matrix_off_diagonal_range" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix off-diagonal range")
  assert_true(tfa.metrics.MatrixOffDiagonalRange ==
    tfa.metrics.matrix_off_diagonal_range)
end)

test("tensor_mean averages all entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmean_tensor",
    "float32")
  local output = tfa.metrics.tensor_mean(graph, tensor,
    { name = "tensor_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "tensor mean")
  assert_true(tfa.metrics.TensorMean == tfa.metrics.tensor_mean)
end)

test("tensor_variance computes population variance", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tvar_tensor",
    "float32")
  local output = tfa.metrics.tensor_variance(graph, tensor,
    { name = "tensor_variance" })
  local value = run(graph, {}, output)
  near(value, 1.25, 1e-6, "tensor variance")
  assert_true(tfa.metrics.TensorVariance == tfa.metrics.tensor_variance)
end)

test("tensor_std computes population standard deviation", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tstd_tensor",
    "float32")
  local output = tfa.metrics.tensor_std(graph, tensor,
    { name = "tensor_std" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "tensor std")
  assert_true(tfa.metrics.TensorStd == tfa.metrics.tensor_std)
end)

test("tensor_l1_norm sums absolute entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl1_tensor",
    "float32")
  local output = tfa.metrics.tensor_l1_norm(graph, tensor,
    { name = "tensor_l1" })
  local value = run(graph, {}, output)
  near(value, 10, 1e-6, "tensor L1 norm")
  assert_true(tfa.metrics.TensorL1Norm == tfa.metrics.tensor_l1_norm)
end)

test("tensor_l2_norm computes Euclidean norm", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl2_tensor",
    "float32")
  local output = tfa.metrics.tensor_l2_norm(graph, tensor,
    { name = "tensor_l2" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(30), 1e-6, "tensor L2 norm")
  assert_true(tfa.metrics.TensorL2Norm == tfa.metrics.tensor_l2_norm)
end)

test("tensor_l1_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl1l_tensor",
    "float32")
  local output = tfa.losses.tensor_l1_loss(graph, tensor, tensor,
    { name = "tensor_l1_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor L1 loss")
  assert_true(tfa.losses.TensorL1Loss == tfa.losses.tensor_l1_loss)
end)

test("tensor_l2_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl2l_tensor",
    "float32")
  local output = tfa.losses.tensor_l2_loss(graph, tensor, tensor,
    { name = "tensor_l2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor L2 loss")
  assert_true(tfa.losses.TensorL2Loss == tfa.losses.tensor_l2_loss)
end)

test("tensor_rmse_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "trmse_tensor",
    "float32")
  local output = tfa.losses.tensor_rmse_loss(graph, tensor, tensor,
    { name = "tensor_rmse_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor RMSE loss")
  assert_true(tfa.losses.TensorRMSELoss == tfa.losses.tensor_rmse_loss)
end)

test("tensor_max_error is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmax_tensor",
    "float32")
  local output = tfa.losses.tensor_max_error(graph, tensor, tensor,
    { name = "tensor_max_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor max error")
  assert_true(tfa.losses.TensorMaxError == tfa.losses.tensor_max_error)
end)

test("tensor_cosine_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tcos_tensor",
    "float32")
  local output = tfa.losses.tensor_cosine_loss(graph, tensor, tensor,
    { name = "tensor_cosine_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor cosine loss")
  assert_true(tfa.losses.TensorCosineLoss == tfa.losses.tensor_cosine_loss)
end)

test("tensor_l1_distance is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl1d_tensor",
    "float32")
  local output = tfa.metrics.tensor_l1_distance(graph, tensor, tensor,
    { name = "tensor_l1_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor L1 distance")
  assert_true(tfa.metrics.TensorL1Distance == tfa.metrics.tensor_l1_distance)
end)

test("tensor_l2_distance is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl2d_tensor",
    "float32")
  local output = tfa.metrics.tensor_l2_distance(graph, tensor, tensor,
    { name = "tensor_l2_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor L2 distance")
  assert_true(tfa.metrics.TensorL2Distance == tfa.metrics.tensor_l2_distance)
end)

test("tensor_frobenius_distance is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tfd_tensor",
    "float32")
  local output = tfa.metrics.tensor_frobenius_distance(graph, tensor, tensor,
    { name = "tensor_frobenius_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor Frobenius distance")
  assert_true(tfa.metrics.TensorFrobeniusDistance ==
    tfa.metrics.tensor_frobenius_distance)
end)

test("tensor_relative_error is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tre_tensor",
    "float32")
  local output = tfa.metrics.tensor_relative_error(graph, tensor, tensor,
    { name = "tensor_relative_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor relative error")
  assert_true(tfa.metrics.TensorRelativeError ==
    tfa.metrics.tensor_relative_error)
end)

test("tensor_cosine_similarity is one for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tcos_tensor",
    "float32")
  local output = tfa.metrics.tensor_cosine_similarity(graph, tensor, tensor,
    { name = "tensor_cosine_similarity" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor cosine similarity")
  assert_true(tfa.metrics.TensorCosineSimilarity ==
    tfa.metrics.tensor_cosine_similarity)
end)

test("tensor_max returns largest entry", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmaxv_tensor",
    "float32")
  local output = tfa.metrics.tensor_max(graph, tensor, { name = "tensor_max" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "tensor max")
  assert_true(tfa.metrics.TensorMax == tfa.metrics.tensor_max)
end)

test("tensor_min returns smallest entry", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tminv_tensor",
    "float32")
  local output = tfa.metrics.tensor_min(graph, tensor, { name = "tensor_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor min")
  assert_true(tfa.metrics.TensorMin == tfa.metrics.tensor_min)
end)

test("tensor_range measures max minus min", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "trange_tensor",
    "float32")
  local output = tfa.metrics.tensor_range(graph, tensor,
    { name = "tensor_range" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "tensor range")
  assert_true(tfa.metrics.TensorRange == tfa.metrics.tensor_range)
end)

test("tensor_absolute_mean averages absolute entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tabs_tensor",
    "float32")
  local output = tfa.metrics.tensor_absolute_mean(graph, tensor,
    { name = "tensor_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "tensor absolute mean")
  assert_true(tfa.metrics.TensorAbsoluteMean ==
    tfa.metrics.tensor_absolute_mean)
end)

test("tensor_positive_ratio counts positive entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tpos_tensor",
    "float32")
  local output = tfa.metrics.tensor_positive_ratio(graph, tensor,
    { name = "tensor_positive_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor positive ratio")
  assert_true(tfa.metrics.TensorPositiveRatio ==
    tfa.metrics.tensor_positive_ratio)
end)

test("tensor_positive_count counts positive entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tposc_tensor",
    "float32")
  local output = tfa.metrics.tensor_positive_count(graph, tensor,
    { name = "tensor_positive_count" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "tensor positive count")
  assert_true(tfa.metrics.TensorPositiveCount ==
    tfa.metrics.tensor_positive_count)
end)

test("tensor_negative_count counts negative entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tnegc_tensor",
    "float32")
  local output = tfa.metrics.tensor_negative_count(graph, tensor,
    { name = "tensor_negative_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor negative count")
  assert_true(tfa.metrics.TensorNegativeCount ==
    tfa.metrics.tensor_negative_count)
end)

test("tensor_zero_count counts zero entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tzeroc_tensor",
    "float32")
  local output = tfa.metrics.tensor_zero_count(graph, tensor,
    { name = "tensor_zero_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor zero count")
  assert_true(tfa.metrics.TensorZeroCount == tfa.metrics.tensor_zero_count)
end)

test("tensor_nonzero_count counts nonzero entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tnzc_tensor",
    "float32")
  local output = tfa.metrics.tensor_nonzero_count(graph, tensor,
    { name = "tensor_nonzero_count" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "tensor nonzero count")
  assert_true(tfa.metrics.TensorNonzeroCount ==
    tfa.metrics.tensor_nonzero_count)
end)

test("tensor_absolute_max returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tabsmax_tensor",
    "float32")
  local output = tfa.metrics.tensor_absolute_max(graph, tensor,
    { name = "tensor_absolute_max" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "tensor absolute max")
  assert_true(tfa.metrics.TensorAbsoluteMax ==
    tfa.metrics.tensor_absolute_max)
end)

test("tensor_l1_regularization_loss averages absolute entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl1r_tensor",
    "float32")
  local output = tfa.losses.tensor_l1_regularization_loss(graph, tensor,
    { name = "tensor_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "tensor L1 regularization")
  assert_true(tfa.losses.TensorL1RegularizationLoss ==
    tfa.losses.tensor_l1_regularization_loss)
end)

test("tensor_l2_regularization_loss averages squared entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tl2r_tensor",
    "float32")
  local output = tfa.losses.tensor_l2_regularization_loss(graph, tensor,
    { name = "tensor_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 7.5, 1e-6, "tensor L2 regularization")
  assert_true(tfa.losses.TensorL2RegularizationLoss ==
    tfa.losses.tensor_l2_regularization_loss)
end)

test("tensor_frobenius_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tfr_tensor",
    "float32")
  local output = tfa.losses.tensor_frobenius_regularization_loss(graph,
    tensor, { name = "tensor_frobenius_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(30), 1e-6, "tensor Frobenius regularization")
  assert_true(tfa.losses.TensorFrobeniusRegularizationLoss ==
    tfa.losses.tensor_frobenius_regularization_loss)
end)

test("tensor_max_regularization_loss returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmxr_tensor",
    "float32")
  local output = tfa.losses.tensor_max_regularization_loss(graph, tensor,
    { name = "tensor_max_reg" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "tensor max regularization")
  assert_true(tfa.losses.TensorMaxRegularizationLoss ==
    tfa.losses.tensor_max_regularization_loss)
end)

test("tensor_range_regularization_loss measures entry range", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "trgr_tensor",
    "float32")
  local output = tfa.losses.tensor_range_regularization_loss(graph, tensor,
    { name = "tensor_range_reg" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "tensor range regularization")
  assert_true(tfa.losses.TensorRangeRegularizationLoss ==
    tfa.losses.tensor_range_regularization_loss)
end)

test("vector_l1_regularization_loss averages absolute entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl1r_vector", "float32")
  local output = tfa.losses.vector_l1_regularization_loss(graph, vector,
    { name = "vector_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 3.5, 1e-6, "vector L1 regularization")
  assert_true(tfa.losses.VectorL1RegularizationLoss ==
    tfa.losses.vector_l1_regularization_loss)
end)

test("vector_l2_regularization_loss averages squared entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vl2r_vector", "float32")
  local output = tfa.losses.vector_l2_regularization_loss(graph, vector,
    { name = "vector_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 12.5, 1e-6, "vector L2 regularization")
  assert_true(tfa.losses.VectorL2RegularizationLoss ==
    tfa.losses.vector_l2_regularization_loss)
end)

test("vector_euclidean_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "veur_vector", "float32")
  local output = tfa.losses.vector_euclidean_regularization_loss(graph,
    vector, { name = "vector_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "vector Euclidean regularization")
  assert_true(tfa.losses.VectorEuclideanRegularizationLoss ==
    tfa.losses.vector_euclidean_regularization_loss)
end)

test("vector_max_regularization_loss returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmxr_vector", "float32")
  local output = tfa.losses.vector_max_regularization_loss(graph, vector,
    { name = "vector_max_reg" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "vector max regularization")
  assert_true(tfa.losses.VectorMaxRegularizationLoss ==
    tfa.losses.vector_max_regularization_loss)
end)

test("vector_range_regularization_loss measures entry range", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vrgr_vector", "float32")
  local output = tfa.losses.vector_range_regularization_loss(graph, vector,
    { name = "vector_range_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector range regularization")
  assert_true(tfa.losses.VectorRangeRegularizationLoss ==
    tfa.losses.vector_range_regularization_loss)
end)

test("vector_positive_count counts positive entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vposc_vector",
    "float32")
  local output = tfa.metrics.vector_positive_count(graph, vector,
    { name = "vector_positive_count" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "vector positive count")
  assert_true(tfa.metrics.VectorPositiveCount ==
    tfa.metrics.vector_positive_count)
end)

test("vector_negative_count counts negative entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vnegc_vector",
    "float32")
  local output = tfa.metrics.vector_negative_count(graph, vector,
    { name = "vector_negative_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector negative count")
  assert_true(tfa.metrics.VectorNegativeCount ==
    tfa.metrics.vector_negative_count)
end)

test("vector_zero_count counts zero entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vzeroc_vector",
    "float32")
  local output = tfa.metrics.vector_zero_count(graph, vector,
    { name = "vector_zero_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector zero count")
  assert_true(tfa.metrics.VectorZeroCount == tfa.metrics.vector_zero_count)
end)

test("vector_nonzero_count counts nonzero entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vnzc_vector",
    "float32")
  local output = tfa.metrics.vector_nonzero_count(graph, vector,
    { name = "vector_nonzero_count" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "vector nonzero count")
  assert_true(tfa.metrics.VectorNonzeroCount ==
    tfa.metrics.vector_nonzero_count)
end)

test("vector_absolute_max returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vabsmax_vector",
    "float32")
  local output = tfa.metrics.vector_absolute_max(graph, vector,
    { name = "vector_absolute_max" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "vector absolute max")
  assert_true(tfa.metrics.VectorAbsoluteMax ==
    tfa.metrics.vector_absolute_max)
end)

test("matrix_positive_count counts positive entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mposc_matrix",
    "float32")
  local output = tfa.metrics.matrix_positive_count(graph, matrix,
    { name = "matrix_positive_count" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "matrix positive count")
  assert_true(tfa.metrics.MatrixPositiveCount ==
    tfa.metrics.matrix_positive_count)
end)

test("matrix_negative_count counts negative entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mnegc_matrix",
    "float32")
  local output = tfa.metrics.matrix_negative_count(graph, matrix,
    { name = "matrix_negative_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix negative count")
  assert_true(tfa.metrics.MatrixNegativeCount ==
    tfa.metrics.matrix_negative_count)
end)

test("matrix_zero_count counts zero entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mzeroc_matrix",
    "float32")
  local output = tfa.metrics.matrix_zero_count(graph, matrix,
    { name = "matrix_zero_count" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix zero count")
  assert_true(tfa.metrics.MatrixZeroCount == tfa.metrics.matrix_zero_count)
end)

test("matrix_nonzero_count counts nonzero entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mnzc_matrix",
    "float32")
  local output = tfa.metrics.matrix_nonzero_count(graph, matrix,
    { name = "matrix_nonzero_count" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "matrix nonzero count")
  assert_true(tfa.metrics.MatrixNonzeroCount ==
    tfa.metrics.matrix_nonzero_count)
end)

test("matrix_entrywise_sum sums entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "msum_matrix",
    "float32")
  local output = tfa.metrics.matrix_entrywise_sum(graph, matrix,
    { name = "matrix_entrywise_sum" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix entrywise sum")
  assert_true(tfa.metrics.MatrixEntrywiseSum ==
    tfa.metrics.matrix_entrywise_sum)
end)

test("vector_sum sums entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vsum_vector",
    "float32")
  local output = tfa.metrics.vector_sum(graph, vector,
    { name = "vector_sum" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "vector sum")
  assert_true(tfa.metrics.VectorSum == tfa.metrics.vector_sum)
end)

test("vector_range measures max minus min", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vrange_vector",
    "float32")
  local output = tfa.metrics.vector_range(graph, vector,
    { name = "vector_range" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "vector range")
  assert_true(tfa.metrics.VectorRange == tfa.metrics.vector_range)
end)

test("vector_absolute_mean averages absolute entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vabsmean_vector",
    "float32")
  local output = tfa.metrics.vector_absolute_mean(graph, vector,
    { name = "vector_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, 1.5, 1e-6, "vector absolute mean")
  assert_true(tfa.metrics.VectorAbsoluteMean ==
    tfa.metrics.vector_absolute_mean)
end)

test("vector_positive_ratio counts positive entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vposr_vector",
    "float32")
  local output = tfa.metrics.vector_positive_ratio(graph, vector,
    { name = "vector_positive_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "vector positive ratio")
  assert_true(tfa.metrics.VectorPositiveRatio ==
    tfa.metrics.vector_positive_ratio)
end)

test("vector_negative_ratio counts negative entries", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { -1, 0, 2, 3 }, "vnegr_vector",
    "float32")
  local output = tfa.metrics.vector_negative_ratio(graph, vector,
    { name = "vector_negative_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "vector negative ratio")
  assert_true(tfa.metrics.VectorNegativeRatio ==
    tfa.metrics.vector_negative_ratio)
end)

test("tensor_negative_ratio counts negative entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tnegr_tensor",
    "float32")
  local output = tfa.metrics.tensor_negative_ratio(graph, tensor,
    { name = "tensor_negative_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "tensor negative ratio")
  assert_true(tfa.metrics.TensorNegativeRatio ==
    tfa.metrics.tensor_negative_ratio)
end)

test("tensor_zero_ratio counts zero entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tzeror_tensor",
    "float32")
  local output = tfa.metrics.tensor_zero_ratio(graph, tensor,
    { name = "tensor_zero_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "tensor zero ratio")
  assert_true(tfa.metrics.TensorZeroRatio == tfa.metrics.tensor_zero_ratio)
end)

test("tensor_nonzero_ratio counts nonzero entries", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tnzr_tensor",
    "float32")
  local output = tfa.metrics.tensor_nonzero_ratio(graph, tensor,
    { name = "tensor_nonzero_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "tensor nonzero ratio")
  assert_true(tfa.metrics.TensorNonzeroRatio ==
    tfa.metrics.tensor_nonzero_ratio)
end)

test("tensor_absolute_min returns minimum absolute entry", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tabsmin_tensor",
    "float32")
  local output = tfa.metrics.tensor_absolute_min(graph, tensor,
    { name = "tensor_absolute_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor absolute min")
  assert_true(tfa.metrics.TensorAbsoluteMin ==
    tfa.metrics.tensor_absolute_min)
end)

test("tensor_midrange averages min and max", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "tmidr_tensor",
    "float32")
  local output = tfa.metrics.tensor_midrange(graph, tensor,
    { name = "tensor_midrange" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor midrange")
  assert_true(tfa.metrics.TensorMidrange == tfa.metrics.tensor_midrange)
end)

test("matrix_zero_ratio counts zero entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mzeror_matrix",
    "float32")
  local output = tfa.metrics.matrix_zero_ratio(graph, matrix,
    { name = "matrix_zero_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "matrix zero ratio")
  assert_true(tfa.metrics.MatrixZeroRatio == tfa.metrics.matrix_zero_ratio)
end)

test("matrix_nonzero_ratio counts nonzero entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mnzr_matrix",
    "float32")
  local output = tfa.metrics.matrix_nonzero_ratio(graph, matrix,
    { name = "matrix_nonzero_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "matrix nonzero ratio")
  assert_true(tfa.metrics.MatrixNonzeroRatio ==
    tfa.metrics.matrix_nonzero_ratio)
end)

test("matrix_midrange averages min and max", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mmidr_matrix",
    "float32")
  local output = tfa.metrics.matrix_midrange(graph, matrix,
    { name = "matrix_midrange" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix midrange")
  assert_true(tfa.metrics.MatrixMidrange == tfa.metrics.matrix_midrange)
end)

test("matrix_absolute_min returns minimum absolute entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mabsmin_matrix",
    "float32")
  local output = tfa.metrics.matrix_absolute_min(graph, matrix,
    { name = "matrix_absolute_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix absolute min")
  assert_true(tfa.metrics.MatrixAbsoluteMin ==
    tfa.metrics.matrix_absolute_min)
end)

test("matrix_range measures max minus min", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { -1, 0 }, { 2, 3 } }, "mrange_matrix",
    "float32")
  local output = tfa.metrics.matrix_range(graph, matrix,
    { name = "matrix_range" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix range")
  assert_true(tfa.metrics.MatrixRange == tfa.metrics.matrix_range)
end)

test("tensor_huber_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "thuber_tensor",
    "float32")
  local output = tfa.losses.tensor_huber_loss(graph, tensor, tensor,
    { name = "tensor_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor Huber loss")
  assert_true(tfa.losses.TensorHuberLoss == tfa.losses.tensor_huber_loss)
end)

test("tensor_pseudo_huber_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tphuber_tensor",
    "float32")
  local output = tfa.losses.tensor_pseudo_huber_loss(graph, tensor, tensor,
    { name = "tensor_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor pseudo-Huber loss")
  assert_true(tfa.losses.TensorPseudoHuberLoss ==
    tfa.losses.tensor_pseudo_huber_loss)
end)

test("tensor_log_cosh_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tlogcosh_tensor",
    "float32")
  local output = tfa.losses.tensor_log_cosh_loss(graph, tensor, tensor,
    { name = "tensor_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor log-cosh loss")
  assert_true(tfa.losses.TensorLogCoshLoss == tfa.losses.tensor_log_cosh_loss)
end)

test("tensor_charbonnier_loss is zero for equal tensors with zero epsilon", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tcharb_tensor",
    "float32")
  local output = tfa.losses.tensor_charbonnier_loss(graph, tensor, tensor,
    { epsilon = 0, name = "tensor_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor Charbonnier loss")
  assert_true(tfa.losses.TensorCharbonnierLoss ==
    tfa.losses.tensor_charbonnier_loss)
end)

test("tensor_pinball_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tpinball_tensor",
    "float32")
  local output = tfa.losses.tensor_pinball_loss(graph, tensor, tensor,
    { name = "tensor_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor pinball loss")
  assert_true(tfa.losses.TensorPinballLoss == tfa.losses.tensor_pinball_loss)
end)

test("vector_huber_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vhuber_vector", "float32")
  local output = tfa.losses.vector_huber_loss(graph, vector, vector,
    { name = "vector_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector Huber loss")
  assert_true(tfa.losses.VectorHuberLoss == tfa.losses.vector_huber_loss)
end)

test("vector_pseudo_huber_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vphuber_vector", "float32")
  local output = tfa.losses.vector_pseudo_huber_loss(graph, vector, vector,
    { name = "vector_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector pseudo-Huber loss")
  assert_true(tfa.losses.VectorPseudoHuberLoss ==
    tfa.losses.vector_pseudo_huber_loss)
end)

test("vector_log_cosh_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vlogcosh_vector", "float32")
  local output = tfa.losses.vector_log_cosh_loss(graph, vector, vector,
    { name = "vector_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector log-cosh loss")
  assert_true(tfa.losses.VectorLogCoshLoss ==
    tfa.losses.vector_log_cosh_loss)
end)

test("vector_charbonnier_loss is zero for equal vectors with zero epsilon", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vcharb_vector", "float32")
  local output = tfa.losses.vector_charbonnier_loss(graph, vector, vector,
    { epsilon = 0, name = "vector_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector Charbonnier loss")
  assert_true(tfa.losses.VectorCharbonnierLoss ==
    tfa.losses.vector_charbonnier_loss)
end)

test("vector_pinball_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vpinball_vector", "float32")
  local output = tfa.losses.vector_pinball_loss(graph, vector, vector,
    { name = "vector_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector pinball loss")
  assert_true(tfa.losses.VectorPinballLoss ==
    tfa.losses.vector_pinball_loss)
end)

test("matrix_huber_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mhuber_matrix",
    "float32")
  local output = tfa.losses.matrix_huber_loss(graph, matrix, matrix,
    { name = "matrix_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix Huber loss")
  assert_true(tfa.losses.MatrixHuberLoss == tfa.losses.matrix_huber_loss)
end)

test("matrix_pseudo_huber_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mphuber_matrix",
    "float32")
  local output = tfa.losses.matrix_pseudo_huber_loss(graph, matrix, matrix,
    { name = "matrix_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix pseudo-Huber loss")
  assert_true(tfa.losses.MatrixPseudoHuberLoss ==
    tfa.losses.matrix_pseudo_huber_loss)
end)

test("matrix_log_cosh_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mlogcosh_matrix",
    "float32")
  local output = tfa.losses.matrix_log_cosh_loss(graph, matrix, matrix,
    { name = "matrix_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix log-cosh loss")
  assert_true(tfa.losses.MatrixLogCoshLoss == tfa.losses.matrix_log_cosh_loss)
end)

test("matrix_charbonnier_loss is zero for equal matrices with zero epsilon", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mcharb_matrix",
    "float32")
  local output = tfa.losses.matrix_charbonnier_loss(graph, matrix, matrix,
    { epsilon = 0, name = "matrix_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix Charbonnier loss")
  assert_true(tfa.losses.MatrixCharbonnierLoss ==
    tfa.losses.matrix_charbonnier_loss)
end)

test("matrix_pinball_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mpinball_matrix",
    "float32")
  local output = tfa.losses.matrix_pinball_loss(graph, matrix, matrix,
    { name = "matrix_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix pinball loss")
  assert_true(tfa.losses.MatrixPinballLoss == tfa.losses.matrix_pinball_loss)
end)

test("curve_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "chuber_curve", "float32")
  local output = tfa.losses.curve_huber_loss(graph, curve, curve,
    { name = "curve_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve Huber loss")
  assert_true(tfa.losses.CurveHuberLoss == tfa.losses.curve_huber_loss)
end)

test("curve_pseudo_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "cphuber_curve", "float32")
  local output = tfa.losses.curve_pseudo_huber_loss(graph, curve, curve,
    { name = "curve_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pseudo-Huber loss")
  assert_true(tfa.losses.CurvePseudoHuberLoss ==
    tfa.losses.curve_pseudo_huber_loss)
end)

test("curve_log_cosh_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "clogcosh_curve", "float32")
  local output = tfa.losses.curve_log_cosh_loss(graph, curve, curve,
    { name = "curve_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve log-cosh loss")
  assert_true(tfa.losses.CurveLogCoshLoss == tfa.losses.curve_log_cosh_loss)
end)

test("curve_charbonnier_loss is zero for equal curves with zero epsilon", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "ccharb_curve", "float32")
  local output = tfa.losses.curve_charbonnier_loss(graph, curve, curve,
    { epsilon = 0, name = "curve_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve Charbonnier loss")
  assert_true(tfa.losses.CurveCharbonnierLoss ==
    tfa.losses.curve_charbonnier_loss)
end)

test("curve_pinball_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 0, 1, 2 }, "cpinball_curve", "float32")
  local output = tfa.losses.curve_pinball_loss(graph, curve, curve,
    { name = "curve_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pinball loss")
  assert_true(tfa.losses.CurvePinballLoss == tfa.losses.curve_pinball_loss)
end)

test("curve_mae is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmae_curve", "float32")
  local output = tfa.metrics.curve_mae(graph, curve, curve,
    { name = "curve_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MAE")
  assert_true(tfa.metrics.CurveMAE == tfa.metrics.curve_mae)
end)

test("curve_mse is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmse_curve", "float32")
  local output = tfa.metrics.curve_mse(graph, curve, curve,
    { name = "curve_mse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MSE")
  assert_true(tfa.metrics.CurveMSE == tfa.metrics.curve_mse)
end)

test("curve_rmse is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "crmse_curve", "float32")
  local output = tfa.metrics.curve_rmse(graph, curve, curve,
    { name = "curve_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve RMSE")
  assert_true(tfa.metrics.CurveRMSE == tfa.metrics.curve_rmse)
end)

test("curve_mape is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmape_curve", "float32")
  local output = tfa.metrics.curve_mape(graph, curve, curve,
    { name = "curve_mape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MAPE")
  assert_true(tfa.metrics.CurveMAPE == tfa.metrics.curve_mape)
end)

test("curve_smape is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "csmape_curve", "float32")
  local output = tfa.metrics.curve_smape(graph, curve, curve,
    { name = "curve_smape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve SMAPE")
  assert_true(tfa.metrics.CurveSMAPE == tfa.metrics.curve_smape)
end)

test("curve_bias is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cbias_curve", "float32")
  local output = tfa.metrics.curve_bias(graph, curve, curve,
    { name = "curve_bias" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bias")
  assert_true(tfa.metrics.CurveBias == tfa.metrics.curve_bias)
end)

test("curve_max_abs_error is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmaxerr_curve", "float32")
  local output = tfa.metrics.curve_max_abs_error(graph, curve, curve,
    { name = "curve_max_abs_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve max abs error")
  assert_true(tfa.metrics.CurveMaxAbsError ==
    tfa.metrics.curve_max_abs_error)
end)

test("curve_r2_score is one for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cr2_curve", "float32")
  local output = tfa.metrics.curve_r2_score(graph, curve, curve,
    { name = "curve_r2_score" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve R2 score")
  assert_true(tfa.metrics.CurveR2Score == tfa.metrics.curve_r2_score)
end)

test("curve_explained_variance is one for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cev_curve", "float32")
  local output = tfa.metrics.curve_explained_variance(graph, curve, curve,
    { name = "curve_explained_variance" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve explained variance")
  assert_true(tfa.metrics.CurveExplainedVariance ==
    tfa.metrics.curve_explained_variance)
end)

test("curve_msle is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmsle_curve", "float32")
  local output = tfa.metrics.curve_msle(graph, curve, curve,
    { name = "curve_msle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MSLE")
  assert_true(tfa.metrics.CurveMSLE == tfa.metrics.curve_msle)
end)

test("vector_mae is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmae_vector", "float32")
  local output = tfa.metrics.vector_mae(graph, vector, vector,
    { name = "vector_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MAE")
  assert_true(tfa.metrics.VectorMAE == tfa.metrics.vector_mae)
end)

test("vector_mse is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmse_vector", "float32")
  local output = tfa.metrics.vector_mse(graph, vector, vector,
    { name = "vector_mse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MSE")
  assert_true(tfa.metrics.VectorMSE == tfa.metrics.vector_mse)
end)

test("vector_rmse is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vrmse_vector", "float32")
  local output = tfa.metrics.vector_rmse(graph, vector, vector,
    { name = "vector_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector RMSE")
  assert_true(tfa.metrics.VectorRMSE == tfa.metrics.vector_rmse)
end)

test("vector_mape is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmape_vector", "float32")
  local output = tfa.metrics.vector_mape(graph, vector, vector,
    { name = "vector_mape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MAPE")
  assert_true(tfa.metrics.VectorMAPE == tfa.metrics.vector_mape)
end)

test("vector_smape is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vsmape_vector", "float32")
  local output = tfa.metrics.vector_smape(graph, vector, vector,
    { name = "vector_smape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector SMAPE")
  assert_true(tfa.metrics.VectorSMAPE == tfa.metrics.vector_smape)
end)

test("matrix_mae is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmae_matrix",
    "float32")
  local output = tfa.metrics.matrix_mae(graph, matrix, matrix,
    { name = "matrix_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MAE")
  assert_true(tfa.metrics.MatrixMAE == tfa.metrics.matrix_mae)
end)

test("matrix_mse is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmse_matrix",
    "float32")
  local output = tfa.metrics.matrix_mse(graph, matrix, matrix,
    { name = "matrix_mse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MSE")
  assert_true(tfa.metrics.MatrixMSE == tfa.metrics.matrix_mse)
end)

test("matrix_rmse is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mrmse_matrix",
    "float32")
  local output = tfa.metrics.matrix_rmse(graph, matrix, matrix,
    { name = "matrix_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix RMSE")
  assert_true(tfa.metrics.MatrixRMSE == tfa.metrics.matrix_rmse)
end)

test("matrix_mape is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmape_matrix",
    "float32")
  local output = tfa.metrics.matrix_mape(graph, matrix, matrix,
    { name = "matrix_mape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MAPE")
  assert_true(tfa.metrics.MatrixMAPE == tfa.metrics.matrix_mape)
end)

test("matrix_smape is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "msmape_matrix",
    "float32")
  local output = tfa.metrics.matrix_smape(graph, matrix, matrix,
    { name = "matrix_smape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix SMAPE")
  assert_true(tfa.metrics.MatrixSMAPE == tfa.metrics.matrix_smape)
end)

test("tensor_mae is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmae_tensor",
    "float32")
  local output = tfa.metrics.tensor_mae(graph, tensor, tensor,
    { name = "tensor_mae" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MAE")
  assert_true(tfa.metrics.TensorMAE == tfa.metrics.tensor_mae)
end)

test("tensor_mse is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmse_tensor",
    "float32")
  local output = tfa.metrics.tensor_mse(graph, tensor, tensor,
    { name = "tensor_mse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MSE")
  assert_true(tfa.metrics.TensorMSE == tfa.metrics.tensor_mse)
end)

test("tensor_rmse is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "trmse2_tensor",
    "float32")
  local output = tfa.metrics.tensor_rmse(graph, tensor, tensor,
    { name = "tensor_rmse" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor RMSE")
  assert_true(tfa.metrics.TensorRMSE == tfa.metrics.tensor_rmse)
end)

test("tensor_mape is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmape_tensor",
    "float32")
  local output = tfa.metrics.tensor_mape(graph, tensor, tensor,
    { name = "tensor_mape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MAPE")
  assert_true(tfa.metrics.TensorMAPE == tfa.metrics.tensor_mape)
end)

test("tensor_smape is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tsmape_tensor",
    "float32")
  local output = tfa.metrics.tensor_smape(graph, tensor, tensor,
    { name = "tensor_smape" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor SMAPE")
  assert_true(tfa.metrics.TensorSMAPE == tfa.metrics.tensor_smape)
end)

test("vector_bias is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vbias_vector", "float32")
  local output = tfa.metrics.vector_bias(graph, vector, vector,
    { name = "vector_bias" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector bias")
  assert_true(tfa.metrics.VectorBias == tfa.metrics.vector_bias)
end)

test("vector_max_abs_error is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmaxerr_vector", "float32")
  local output = tfa.metrics.vector_max_abs_error(graph, vector, vector,
    { name = "vector_max_abs_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector max abs error")
  assert_true(tfa.metrics.VectorMaxAbsError ==
    tfa.metrics.vector_max_abs_error)
end)

test("vector_r2_score is one for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vr2_vector", "float32")
  local output = tfa.metrics.vector_r2_score(graph, vector, vector,
    { name = "vector_r2_score" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector R2 score")
  assert_true(tfa.metrics.VectorR2Score == tfa.metrics.vector_r2_score)
end)

test("vector_explained_variance is one for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vev_vector", "float32")
  local output = tfa.metrics.vector_explained_variance(graph, vector, vector,
    { name = "vector_explained_variance" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "vector explained variance")
  assert_true(tfa.metrics.VectorExplainedVariance ==
    tfa.metrics.vector_explained_variance)
end)

test("vector_msle is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmsle_vector", "float32")
  local output = tfa.metrics.vector_msle(graph, vector, vector,
    { name = "vector_msle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MSLE")
  assert_true(tfa.metrics.VectorMSLE == tfa.metrics.vector_msle)
end)

test("matrix_bias is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mbias_matrix",
    "float32")
  local output = tfa.metrics.matrix_bias(graph, matrix, matrix,
    { name = "matrix_bias" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix bias")
  assert_true(tfa.metrics.MatrixBias == tfa.metrics.matrix_bias)
end)

test("matrix_max_abs_error is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmaxerr_matrix",
    "float32")
  local output = tfa.metrics.matrix_max_abs_error(graph, matrix, matrix,
    { name = "matrix_max_abs_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix max abs error")
  assert_true(tfa.metrics.MatrixMaxAbsError ==
    tfa.metrics.matrix_max_abs_error)
end)

test("matrix_r2_score is one for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mr2_matrix",
    "float32")
  local output = tfa.metrics.matrix_r2_score(graph, matrix, matrix,
    { name = "matrix_r2_score" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix R2 score")
  assert_true(tfa.metrics.MatrixR2Score == tfa.metrics.matrix_r2_score)
end)

test("matrix_explained_variance is one for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mev_matrix",
    "float32")
  local output = tfa.metrics.matrix_explained_variance(graph, matrix, matrix,
    { name = "matrix_explained_variance" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "matrix explained variance")
  assert_true(tfa.metrics.MatrixExplainedVariance ==
    tfa.metrics.matrix_explained_variance)
end)

test("matrix_msle is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmsle_matrix",
    "float32")
  local output = tfa.metrics.matrix_msle(graph, matrix, matrix,
    { name = "matrix_msle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MSLE")
  assert_true(tfa.metrics.MatrixMSLE == tfa.metrics.matrix_msle)
end)

test("tensor_bias is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tbias_tensor",
    "float32")
  local output = tfa.metrics.tensor_bias(graph, tensor, tensor,
    { name = "tensor_bias" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor bias")
  assert_true(tfa.metrics.TensorBias == tfa.metrics.tensor_bias)
end)

test("tensor_max_abs_error is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmaxerr_tensor",
    "float32")
  local output = tfa.metrics.tensor_max_abs_error(graph, tensor, tensor,
    { name = "tensor_max_abs_error" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor max abs error")
  assert_true(tfa.metrics.TensorMaxAbsError ==
    tfa.metrics.tensor_max_abs_error)
end)

test("tensor_r2_score is one for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tr2_tensor",
    "float32")
  local output = tfa.metrics.tensor_r2_score(graph, tensor, tensor,
    { name = "tensor_r2_score" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor R2 score")
  assert_true(tfa.metrics.TensorR2Score == tfa.metrics.tensor_r2_score)
end)

test("tensor_explained_variance is one for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tev_tensor",
    "float32")
  local output = tfa.metrics.tensor_explained_variance(graph, tensor, tensor,
    { name = "tensor_explained_variance" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "tensor explained variance")
  assert_true(tfa.metrics.TensorExplainedVariance ==
    tfa.metrics.tensor_explained_variance)
end)

test("tensor_msle is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmsle_tensor",
    "float32")
  local output = tfa.metrics.tensor_msle(graph, tensor, tensor,
    { name = "tensor_msle" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MSLE")
  assert_true(tfa.metrics.TensorMSLE == tfa.metrics.tensor_msle)
end)

test("curve_l1_regularization_loss averages absolute entries", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cl1r_curve", "float32")
  local output = tfa.losses.curve_l1_regularization_loss(graph, curve,
    { name = "curve_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve L1 regularization")
  assert_true(tfa.losses.CurveL1RegularizationLoss ==
    tfa.losses.curve_l1_regularization_loss)
end)

test("curve_l2_regularization_loss averages squared entries", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cl2r_curve", "float32")
  local output = tfa.losses.curve_l2_regularization_loss(graph, curve,
    { name = "curve_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 14 / 3, 1e-6, "curve L2 regularization")
  assert_true(tfa.losses.CurveL2RegularizationLoss ==
    tfa.losses.curve_l2_regularization_loss)
end)

test("curve_euclidean_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "ceur_curve", "float32")
  local output = tfa.losses.curve_euclidean_regularization_loss(graph, curve,
    { name = "curve_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(14), 1e-6, "curve Euclidean regularization")
  assert_true(tfa.losses.CurveEuclideanRegularizationLoss ==
    tfa.losses.curve_euclidean_regularization_loss)
end)

test("curve_max_regularization_loss returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmxr_curve", "float32")
  local output = tfa.losses.curve_max_regularization_loss(graph, curve,
    { name = "curve_max_reg" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "curve max regularization")
  assert_true(tfa.losses.CurveMaxRegularizationLoss ==
    tfa.losses.curve_max_regularization_loss)
end)

test("curve_range_regularization_loss measures entry range", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "crgr_curve", "float32")
  local output = tfa.losses.curve_range_regularization_loss(graph, curve,
    { name = "curve_range_reg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve range regularization")
  assert_true(tfa.losses.CurveRangeRegularizationLoss ==
    tfa.losses.curve_range_regularization_loss)
end)

test("matrix_l2_regularization_loss averages squared entries", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "ml2r_matrix",
    "float32")
  local output = tfa.losses.matrix_l2_regularization_loss(graph, matrix,
    { name = "matrix_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 6.25, 1e-6, "matrix L2 regularization")
  assert_true(tfa.losses.MatrixL2RegularizationLoss ==
    tfa.losses.matrix_l2_regularization_loss)
end)

test("matrix_max_regularization_loss returns maximum absolute entry", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "mmxr_matrix",
    "float32")
  local output = tfa.losses.matrix_max_regularization_loss(graph, matrix,
    { name = "matrix_max_reg" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix max regularization")
  assert_true(tfa.losses.MatrixMaxRegularizationLoss ==
    tfa.losses.matrix_max_regularization_loss)
end)

test("matrix_range_regularization_loss measures entry range", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "mrgr_matrix",
    "float32")
  local output = tfa.losses.matrix_range_regularization_loss(graph, matrix,
    { name = "matrix_range_reg" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "matrix range regularization")
  assert_true(tfa.losses.MatrixRangeRegularizationLoss ==
    tfa.losses.matrix_range_regularization_loss)
end)

test("matrix_diagonal_regularization_loss averages squared diagonal", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "mdgr_matrix",
    "float32")
  local output = tfa.losses.matrix_diagonal_regularization_loss(graph, matrix,
    { size = 2, name = "matrix_diagonal_reg" })
  local value = run(graph, {}, output)
  near(value, 8.5, 1e-6, "matrix diagonal regularization")
  assert_true(tfa.losses.MatrixDiagonalRegularizationLoss ==
    tfa.losses.matrix_diagonal_regularization_loss)
end)

test("matrix_off_diagonal_regularization_loss averages squared off-diagonal", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 2, 4 } }, "modgr_matrix",
    "float32")
  local output = tfa.losses.matrix_off_diagonal_regularization_loss(graph,
    matrix, { size = 2, name = "matrix_off_diagonal_reg" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "matrix off-diagonal regularization")
  assert_true(tfa.losses.MatrixOffDiagonalRegularizationLoss ==
    tfa.losses.matrix_off_diagonal_regularization_loss)
end)

test("tensor_mape_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmape_l_tensor",
    "float32")
  local output = tfa.losses.tensor_mape_loss(graph, tensor, tensor,
    { name = "tensor_mape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MAPE loss")
  assert_true(tfa.losses.TensorMAPELoss == tfa.losses.tensor_mape_loss)
end)

test("tensor_smape_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tsmape_l_tensor",
    "float32")
  local output = tfa.losses.tensor_smape_loss(graph, tensor, tensor,
    { name = "tensor_smape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor SMAPE loss")
  assert_true(tfa.losses.TensorSMAPELoss == tfa.losses.tensor_smape_loss)
end)

test("tensor_r2_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tr2_l_tensor",
    "float32")
  local output = tfa.losses.tensor_r2_loss(graph, tensor, tensor,
    { name = "tensor_r2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor R2 loss")
  assert_true(tfa.losses.TensorR2Loss == tfa.losses.tensor_r2_loss)
end)

test("tensor_explained_variance_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tev_l_tensor",
    "float32")
  local output = tfa.losses.tensor_explained_variance_loss(graph, tensor,
    tensor, { name = "tensor_explained_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor explained variance loss")
  assert_true(tfa.losses.TensorExplainedVarianceLoss ==
    tfa.losses.tensor_explained_variance_loss)
end)

test("tensor_msle_loss is zero for equal tensors", function()
  local graph = tf.Graph.new()
  local tensor = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "tmsle_l_tensor",
    "float32")
  local output = tfa.losses.tensor_msle_loss(graph, tensor, tensor,
    { name = "tensor_msle_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "tensor MSLE loss")
  assert_true(tfa.losses.TensorMSLELoss == tfa.losses.tensor_msle_loss)
end)

test("vector_mape_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmape_l_vector", "float32")
  local output = tfa.losses.vector_mape_loss(graph, vector, vector,
    { name = "vector_mape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MAPE loss")
  assert_true(tfa.losses.VectorMAPELoss == tfa.losses.vector_mape_loss)
end)

test("vector_smape_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vsmape_l_vector", "float32")
  local output = tfa.losses.vector_smape_loss(graph, vector, vector,
    { name = "vector_smape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector SMAPE loss")
  assert_true(tfa.losses.VectorSMAPELoss == tfa.losses.vector_smape_loss)
end)

test("vector_r2_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vr2_l_vector", "float32")
  local output = tfa.losses.vector_r2_loss(graph, vector, vector,
    { name = "vector_r2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector R2 loss")
  assert_true(tfa.losses.VectorR2Loss == tfa.losses.vector_r2_loss)
end)

test("vector_explained_variance_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vev_l_vector", "float32")
  local output = tfa.losses.vector_explained_variance_loss(graph, vector,
    vector, { name = "vector_explained_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector explained variance loss")
  assert_true(tfa.losses.VectorExplainedVarianceLoss ==
    tfa.losses.vector_explained_variance_loss)
end)

test("vector_msle_loss is zero for equal vectors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "vmsle_l_vector", "float32")
  local output = tfa.losses.vector_msle_loss(graph, vector, vector,
    { name = "vector_msle_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "vector MSLE loss")
  assert_true(tfa.losses.VectorMSLELoss == tfa.losses.vector_msle_loss)
end)

test("matrix_mape_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmape_l_matrix",
    "float32")
  local output = tfa.losses.matrix_mape_loss(graph, matrix, matrix,
    { name = "matrix_mape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MAPE loss")
  assert_true(tfa.losses.MatrixMAPELoss == tfa.losses.matrix_mape_loss)
end)

test("matrix_smape_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "msmape_l_matrix",
    "float32")
  local output = tfa.losses.matrix_smape_loss(graph, matrix, matrix,
    { name = "matrix_smape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix SMAPE loss")
  assert_true(tfa.losses.MatrixSMAPELoss == tfa.losses.matrix_smape_loss)
end)

test("matrix_r2_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mr2_l_matrix",
    "float32")
  local output = tfa.losses.matrix_r2_loss(graph, matrix, matrix,
    { name = "matrix_r2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix R2 loss")
  assert_true(tfa.losses.MatrixR2Loss == tfa.losses.matrix_r2_loss)
end)

test("matrix_explained_variance_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mev_l_matrix",
    "float32")
  local output = tfa.losses.matrix_explained_variance_loss(graph, matrix,
    matrix, { name = "matrix_explained_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix explained variance loss")
  assert_true(tfa.losses.MatrixExplainedVarianceLoss ==
    tfa.losses.matrix_explained_variance_loss)
end)

test("matrix_msle_loss is zero for equal matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "mmsle_l_matrix",
    "float32")
  local output = tfa.losses.matrix_msle_loss(graph, matrix, matrix,
    { name = "matrix_msle_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "matrix MSLE loss")
  assert_true(tfa.losses.MatrixMSLELoss == tfa.losses.matrix_msle_loss)
end)

test("curve_mape_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmape_l_curve", "float32")
  local output = tfa.losses.curve_mape_loss(graph, curve, curve,
    { name = "curve_mape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MAPE loss")
  assert_true(tfa.losses.CurveMAPELoss == tfa.losses.curve_mape_loss)
end)

test("curve_smape_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "csmape_l_curve", "float32")
  local output = tfa.losses.curve_smape_loss(graph, curve, curve,
    { name = "curve_smape_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve SMAPE loss")
  assert_true(tfa.losses.CurveSMAPELoss == tfa.losses.curve_smape_loss)
end)

test("curve_r2_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cr2_l_curve", "float32")
  local output = tfa.losses.curve_r2_loss(graph, curve, curve,
    { name = "curve_r2_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve R2 loss")
  assert_true(tfa.losses.CurveR2Loss == tfa.losses.curve_r2_loss)
end)

test("curve_explained_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cev_l_curve", "float32")
  local output = tfa.losses.curve_explained_variance_loss(graph, curve,
    curve, { name = "curve_explained_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve explained variance loss")
  assert_true(tfa.losses.CurveExplainedVarianceLoss ==
    tfa.losses.curve_explained_variance_loss)
end)

test("curve_msle_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local curve = tf.constant(graph, { 1, 2, 3 }, "cmsle_l_curve", "float32")
  local output = tfa.losses.curve_msle_loss(graph, curve, curve,
    { name = "curve_msle_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve MSLE loss")
  assert_true(tfa.losses.CurveMSLELoss == tfa.losses.curve_msle_loss)
end)

test("point_distance_mean averages pairwise distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdm_points",
    "float32")
  local output = tfa.metrics.point_distance_mean(graph, points,
    { num_points = 2, name = "point_distance_mean" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance mean")
  assert_true(tfa.metrics.PointDistanceMean == tfa.metrics.point_distance_mean)
end)

test("point_distance_variance is zero for equal distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdv_points",
    "float32")
  local output = tfa.metrics.point_distance_variance(graph, points,
    { num_points = 2, name = "point_distance_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance variance")
  assert_true(tfa.metrics.PointDistanceVariance ==
    tfa.metrics.point_distance_variance)
end)

test("point_distance_std is zero for equal distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pds_points",
    "float32")
  local output = tfa.metrics.point_distance_std(graph, points,
    { num_points = 2, name = "point_distance_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance std")
  assert_true(tfa.metrics.PointDistanceStd == tfa.metrics.point_distance_std)
end)

test("point_distance_max returns maximum distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdx_points",
    "float32")
  local output = tfa.metrics.point_distance_max(graph, points,
    { num_points = 2, name = "point_distance_max" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance max")
  assert_true(tfa.metrics.PointDistanceMax == tfa.metrics.point_distance_max)
end)

test("point_distance_min returns minimum distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdn_points",
    "float32")
  local output = tfa.metrics.point_distance_min(graph, points,
    { num_points = 2, name = "point_distance_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance min")
  assert_true(tfa.metrics.PointDistanceMin == tfa.metrics.point_distance_min)
end)

test("point_distance_mean_loss averages pairwise distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdml_points",
    "float32")
  local output = tfa.losses.point_distance_mean_loss(graph, points,
    { num_points = 2, name = "point_distance_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance mean loss")
  assert_true(tfa.losses.PointDistanceMeanLoss ==
    tfa.losses.point_distance_mean_loss)
end)

test("point_distance_variance_loss is zero for equal distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdvl_points",
    "float32")
  local output = tfa.losses.point_distance_variance_loss(graph, points,
    { num_points = 2, name = "point_distance_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance variance loss")
  assert_true(tfa.losses.PointDistanceVarianceLoss ==
    tfa.losses.point_distance_variance_loss)
end)

test("point_distance_std_loss is zero for equal distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdsl_points",
    "float32")
  local output = tfa.losses.point_distance_std_loss(graph, points,
    { num_points = 2, name = "point_distance_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "point distance std loss")
  assert_true(tfa.losses.PointDistanceStdLoss ==
    tfa.losses.point_distance_std_loss)
end)

test("point_distance_max_loss returns maximum distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdxl_points",
    "float32")
  local output = tfa.losses.point_distance_max_loss(graph, points,
    { num_points = 2, name = "point_distance_max_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance max loss")
  assert_true(tfa.losses.PointDistanceMaxLoss ==
    tfa.losses.point_distance_max_loss)
end)

test("point_distance_min_loss returns minimum distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0, 0 }, { 1, 0, 0 } }, "pdnl_points",
    "float32")
  local output = tfa.losses.point_distance_min_loss(graph, points,
    { num_points = 2, name = "point_distance_min_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point distance min loss")
  assert_true(tfa.losses.PointDistanceMinLoss ==
    tfa.losses.point_distance_min_loss)
end)

test("point_centroid_norm measures distance from origin", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pcn_points",
    "float32")
  local output = tfa.metrics.point_centroid_norm(graph, points,
    { num_points = 2, name = "point_centroid_norm" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "point centroid norm")
  assert_true(tfa.metrics.PointCentroidNorm ==
    tfa.metrics.point_centroid_norm)
end)

test("point_spread measures mean squared distance to centroid", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "psp_points",
    "float32")
  local output = tfa.metrics.point_spread(graph, points,
    { num_points = 2, name = "point_spread" })
  local value = run(graph, {}, output)
  near(value, 1.25, 1e-6, "point spread")
  assert_true(tfa.metrics.PointSpread == tfa.metrics.point_spread)
end)

test("point_radius_max returns maximum distance to centroid", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "prm_points",
    "float32")
  local output = tfa.metrics.point_radius_max(graph, points,
    { num_points = 2, name = "point_radius_max" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "point radius max")
  assert_true(tfa.metrics.PointRadiusMax == tfa.metrics.point_radius_max)
end)

test("point_bbox_diagonal measures bounding-box diagonal", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pbd_points",
    "float32")
  local output = tfa.metrics.point_bbox_diagonal(graph, points,
    { num_points = 2, name = "point_bbox_diagonal" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(5), 1e-6, "point bbox diagonal")
  assert_true(tfa.metrics.PointBBoxDiagonal ==
    tfa.metrics.point_bbox_diagonal)
end)

test("point_bbox_volume multiplies bounding-box extents", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pbv_points",
    "float32")
  local output = tfa.metrics.point_bbox_volume(graph, points,
    { num_points = 2, name = "point_bbox_volume" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point bbox volume")
  assert_true(tfa.metrics.PointBBoxVolume == tfa.metrics.point_bbox_volume)
end)

test("point_centroid_norm_loss measures distance from origin", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pcnl_points",
    "float32")
  local output = tfa.losses.point_centroid_norm_loss(graph, points,
    { num_points = 2, name = "point_centroid_norm_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "point centroid norm loss")
  assert_true(tfa.losses.PointCentroidNormLoss ==
    tfa.losses.point_centroid_norm_loss)
end)

test("point_spread_loss measures mean squared distance to centroid", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pspl_points",
    "float32")
  local output = tfa.losses.point_spread_loss(graph, points,
    { num_points = 2, name = "point_spread_loss" })
  local value = run(graph, {}, output)
  near(value, 1.25, 1e-6, "point spread loss")
  assert_true(tfa.losses.PointSpreadLoss == tfa.losses.point_spread_loss)
end)

test("point_radius_max_loss returns maximum distance to centroid", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "prml_points",
    "float32")
  local output = tfa.losses.point_radius_max_loss(graph, points,
    { num_points = 2, name = "point_radius_max_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "point radius max loss")
  assert_true(tfa.losses.PointRadiusMaxLoss ==
    tfa.losses.point_radius_max_loss)
end)

test("point_bbox_diagonal_loss measures bounding-box diagonal", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pbdl_points",
    "float32")
  local output = tfa.losses.point_bbox_diagonal_loss(graph, points,
    { num_points = 2, name = "point_bbox_diagonal_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(5), 1e-6, "point bbox diagonal loss")
  assert_true(tfa.losses.PointBBoxDiagonalLoss ==
    tfa.losses.point_bbox_diagonal_loss)
end)

test("point_bbox_volume_loss multiplies bounding-box extents", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 2 } }, "pbvl_points",
    "float32")
  local output = tfa.losses.point_bbox_volume_loss(graph, points,
    { num_points = 2, name = "point_bbox_volume_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point bbox volume loss")
  assert_true(tfa.losses.PointBBoxVolumeLoss ==
    tfa.losses.point_bbox_volume_loss)
end)

test("point_nearest_neighbor_mean averages nearest-neighbor distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnm_points", "float32")
  local output = tfa.metrics.point_nearest_neighbor_mean(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_mean" })
  local value = run(graph, {}, output)
  near(value, 4 / 3, 1e-6, "point nearest-neighbor mean")
  assert_true(tfa.metrics.PointNearestNeighborMean ==
    tfa.metrics.point_nearest_neighbor_mean)
end)

test("point_nearest_neighbor_min returns smallest nearest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnn_points", "float32")
  local output = tfa.metrics.point_nearest_neighbor_min(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_min" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point nearest-neighbor min")
  assert_true(tfa.metrics.PointNearestNeighborMin ==
    tfa.metrics.point_nearest_neighbor_min)
end)

test("point_nearest_neighbor_max returns largest nearest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnx_points", "float32")
  local output = tfa.metrics.point_nearest_neighbor_max(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_max" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point nearest-neighbor max")
  assert_true(tfa.metrics.PointNearestNeighborMax ==
    tfa.metrics.point_nearest_neighbor_max)
end)

test("point_farthest_neighbor_mean averages farthest-neighbor distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pfnm_points", "float32")
  local output = tfa.metrics.point_farthest_neighbor_mean(graph, points,
    { num_points = 3, name = "point_farthest_neighbor_mean" })
  local value = run(graph, {}, output)
  near(value, 8 / 3, 1e-6, "point farthest-neighbor mean")
  assert_true(tfa.metrics.PointFarthestNeighborMean ==
    tfa.metrics.point_farthest_neighbor_mean)
end)

test("point_farthest_neighbor_min returns smallest farthest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pfnm2_points", "float32")
  local output = tfa.metrics.point_farthest_neighbor_min(graph, points,
    { num_points = 3, name = "point_farthest_neighbor_min" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point farthest-neighbor min")
  assert_true(tfa.metrics.PointFarthestNeighborMin ==
    tfa.metrics.point_farthest_neighbor_min)
end)

test("point_nearest_neighbor_mean_loss averages nearest-neighbor distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnml_points", "float32")
  local output = tfa.losses.point_nearest_neighbor_mean_loss(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 4 / 3, 1e-6, "point nearest-neighbor mean loss")
  assert_true(tfa.losses.PointNearestNeighborMeanLoss ==
    tfa.losses.point_nearest_neighbor_mean_loss)
end)

test("point_nearest_neighbor_min_loss returns smallest nearest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnnl_points", "float32")
  local output = tfa.losses.point_nearest_neighbor_min_loss(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_min_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "point nearest-neighbor min loss")
  assert_true(tfa.losses.PointNearestNeighborMinLoss ==
    tfa.losses.point_nearest_neighbor_min_loss)
end)

test("point_nearest_neighbor_max_loss returns largest nearest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pnnxl_points", "float32")
  local output = tfa.losses.point_nearest_neighbor_max_loss(graph, points,
    { num_points = 3, name = "point_nearest_neighbor_max_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point nearest-neighbor max loss")
  assert_true(tfa.losses.PointNearestNeighborMaxLoss ==
    tfa.losses.point_nearest_neighbor_max_loss)
end)

test("point_farthest_neighbor_mean_loss averages farthest-neighbor distances", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pfnml_points", "float32")
  local output = tfa.losses.point_farthest_neighbor_mean_loss(graph, points,
    { num_points = 3, name = "point_farthest_neighbor_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 8 / 3, 1e-6, "point farthest-neighbor mean loss")
  assert_true(tfa.losses.PointFarthestNeighborMeanLoss ==
    tfa.losses.point_farthest_neighbor_mean_loss)
end)

test("point_farthest_neighbor_min_loss returns smallest farthest-neighbor distance", function()
  local graph = tf.Graph.new()
  local points = tf.constant(graph, { { 0, 0 }, { 1, 0 }, { 3, 0 } },
    "pfnml2_points", "float32")
  local output = tfa.losses.point_farthest_neighbor_min_loss(graph, points,
    { num_points = 3, name = "point_farthest_neighbor_min_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "point farthest-neighbor min loss")
  assert_true(tfa.losses.PointFarthestNeighborMinLoss ==
    tfa.losses.point_farthest_neighbor_min_loss)
end)

test("curve_slope_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cshuber_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cshuber_y", "float32")
  local output = tfa.losses.curve_slope_huber_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope Huber loss")
  assert_true(tfa.losses.CurveSlopeHuberLoss ==
    tfa.losses.curve_slope_huber_loss)
end)

test("curve_slope_pseudo_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csphuber_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csphuber_y", "float32")
  local output = tfa.losses.curve_slope_pseudo_huber_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope pseudo-Huber loss")
  assert_true(tfa.losses.CurveSlopePseudoHuberLoss ==
    tfa.losses.curve_slope_pseudo_huber_loss)
end)

test("curve_slope_log_cosh_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cslogcosh_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cslogcosh_y", "float32")
  local output = tfa.losses.curve_slope_log_cosh_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope log-cosh loss")
  assert_true(tfa.losses.CurveSlopeLogCoshLoss ==
    tfa.losses.curve_slope_log_cosh_loss)
end)

test("curve_slope_charbonnier_loss is zero for equal curves with zero epsilon", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cscharb_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cscharb_y", "float32")
  local output = tfa.losses.curve_slope_charbonnier_loss(graph, x, y, y,
    { length = 3, epsilon = 0, name = "curve_slope_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope Charbonnier loss")
  assert_true(tfa.losses.CurveSlopeCharbonnierLoss ==
    tfa.losses.curve_slope_charbonnier_loss)
end)

test("curve_slope_pinball_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspinball_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspinball_y", "float32")
  local output = tfa.losses.curve_slope_pinball_loss(graph, x, y, y,
    { length = 3, name = "curve_slope_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope pinball loss")
  assert_true(tfa.losses.CurveSlopePinballLoss ==
    tfa.losses.curve_slope_pinball_loss)
end)

test("curve_curvature_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cchuber_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cchuber_y", "float32")
  local output = tfa.losses.curve_curvature_huber_loss(graph, x, y, y,
    { length = 3, name = "curve_curvature_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature Huber loss")
  assert_true(tfa.losses.CurveCurvatureHuberLoss ==
    tfa.losses.curve_curvature_huber_loss)
end)

test("curve_curvature_pseudo_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccphuber_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccphuber_y", "float32")
  local output = tfa.losses.curve_curvature_pseudo_huber_loss(graph, x, y, y,
    { length = 3, name = "curve_curvature_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature pseudo-Huber loss")
  assert_true(tfa.losses.CurveCurvaturePseudoHuberLoss ==
    tfa.losses.curve_curvature_pseudo_huber_loss)
end)

test("curve_curvature_log_cosh_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cclogcosh_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cclogcosh_y", "float32")
  local output = tfa.losses.curve_curvature_log_cosh_loss(graph, x, y, y,
    { length = 3, name = "curve_curvature_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature log-cosh loss")
  assert_true(tfa.losses.CurveCurvatureLogCoshLoss ==
    tfa.losses.curve_curvature_log_cosh_loss)
end)

test("curve_curvature_charbonnier_loss is zero for equal curves with zero epsilon", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cscharb_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cscharb_y", "float32")
  local output = tfa.losses.curve_curvature_charbonnier_loss(graph, x, y, y,
    { length = 3, epsilon = 0, name = "curve_curvature_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature Charbonnier loss")
  assert_true(tfa.losses.CurveCurvatureCharbonnierLoss ==
    tfa.losses.curve_curvature_charbonnier_loss)
end)

test("curve_curvature_pinball_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccpinball_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "ccpinball_y", "float32")
  local output = tfa.losses.curve_curvature_pinball_loss(graph, x, y, y,
    { length = 3, name = "curve_curvature_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature pinball loss")
  assert_true(tfa.losses.CurveCurvaturePinballLoss ==
    tfa.losses.curve_curvature_pinball_loss)
end)

test("curve_slope_l1_regularization_loss averages absolute slopes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csl1r_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csl1r_y", "float32")
  local output = tfa.losses.curve_slope_l1_regularization_loss(graph, x, y,
    { length = 3, name = "curve_slope_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve slope L1 regularization")
  assert_true(tfa.losses.CurveSlopeL1RegularizationLoss ==
    tfa.losses.curve_slope_l1_regularization_loss)
end)

test("curve_slope_l2_regularization_loss averages squared slopes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csl2r_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csl2r_y", "float32")
  local output = tfa.losses.curve_slope_l2_regularization_loss(graph, x, y,
    { length = 3, name = "curve_slope_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve slope L2 regularization")
  assert_true(tfa.losses.CurveSlopeL2RegularizationLoss ==
    tfa.losses.curve_slope_l2_regularization_loss)
end)

test("curve_slope_euclidean_regularization_loss computes slope norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cseur_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cseur_y", "float32")
  local output = tfa.losses.curve_slope_euclidean_regularization_loss(graph,
    x, y, { length = 3, name = "curve_slope_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve slope Euclidean regularization")
  assert_true(tfa.losses.CurveSlopeEuclideanRegularizationLoss ==
    tfa.losses.curve_slope_euclidean_regularization_loss)
end)

test("curve_slope_max_regularization_loss returns maximum absolute slope", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csmxr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csmxr_y", "float32")
  local output = tfa.losses.curve_slope_max_regularization_loss(graph, x, y,
    { length = 3, name = "curve_slope_max_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve slope max regularization")
  assert_true(tfa.losses.CurveSlopeMaxRegularizationLoss ==
    tfa.losses.curve_slope_max_regularization_loss)
end)

test("curve_slope_range_regularization_loss measures slope range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csrgr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csrgr_y", "float32")
  local output = tfa.losses.curve_slope_range_regularization_loss(graph, x, y,
    { length = 3, name = "curve_slope_range_reg" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope range regularization")
  assert_true(tfa.losses.CurveSlopeRangeRegularizationLoss ==
    tfa.losses.curve_slope_range_regularization_loss)
end)

test("curve_curvature_l1_regularization_loss averages absolute curvature", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccl1r_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccl1r_y", "float32")
  local output = tfa.losses.curve_curvature_l1_regularization_loss(graph, x, y,
    { length = 4, name = "curve_curvature_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "curve curvature L1 regularization")
  assert_true(tfa.losses.CurveCurvatureL1RegularizationLoss ==
    tfa.losses.curve_curvature_l1_regularization_loss)
end)

test("curve_curvature_l2_regularization_loss averages squared curvature", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccl2r_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccl2r_y", "float32")
  local output = tfa.losses.curve_curvature_l2_regularization_loss(graph, x, y,
    { length = 4, name = "curve_curvature_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 6.5, 1e-6, "curve curvature L2 regularization")
  assert_true(tfa.losses.CurveCurvatureL2RegularizationLoss ==
    tfa.losses.curve_curvature_l2_regularization_loss)
end)

test("curve_curvature_euclidean_regularization_loss computes curvature norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cceur_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "cceur_y", "float32")
  local output = tfa.losses.curve_curvature_euclidean_regularization_loss(graph,
    x, y, { length = 4, name = "curve_curvature_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(13), 1e-6,
    "curve curvature Euclidean regularization")
  assert_true(tfa.losses.CurveCurvatureEuclideanRegularizationLoss ==
    tfa.losses.curve_curvature_euclidean_regularization_loss)
end)

test("curve_curvature_max_regularization_loss returns maximum absolute curvature", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccmxr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccmxr_y", "float32")
  local output = tfa.losses.curve_curvature_max_regularization_loss(graph, x, y,
    { length = 4, name = "curve_curvature_max_reg" })
  local value = run(graph, {}, output)
  near(value, 3, 1e-6, "curve curvature max regularization")
  assert_true(tfa.losses.CurveCurvatureMaxRegularizationLoss ==
    tfa.losses.curve_curvature_max_regularization_loss)
end)

test("curve_curvature_range_regularization_loss measures curvature range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccrgr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccrgr_y", "float32")
  local output = tfa.losses.curve_curvature_range_regularization_loss(graph, x,
    y, { length = 4, name = "curve_curvature_range_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve curvature range regularization")
  assert_true(tfa.losses.CurveCurvatureRangeRegularizationLoss ==
    tfa.losses.curve_curvature_range_regularization_loss)
end)

test("curve_signed_area computes cyclic shoelace area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "csa_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "csa_y", "float32")
  local output = tfa.metrics.curve_signed_area(graph, x, y,
    { length = 4, name = "curve_signed_area" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve signed area")
  assert_true(tfa.metrics.CurveSignedArea == tfa.metrics.curve_signed_area)
end)

test("curve_centroid_x averages x coordinates", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccx_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccx_y", "float32")
  local output = tfa.metrics.curve_centroid_x(graph, x, y,
    { length = 4, name = "curve_centroid_x" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve centroid x")
  assert_true(tfa.metrics.CurveCentroidX == tfa.metrics.curve_centroid_x)
end)

test("curve_centroid_y averages y coordinates", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccy_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccy_y", "float32")
  local output = tfa.metrics.curve_centroid_y(graph, x, y,
    { length = 4, name = "curve_centroid_y" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve centroid y")
  assert_true(tfa.metrics.CurveCentroidY == tfa.metrics.curve_centroid_y)
end)

test("curve_centroid_norm measures centroid distance from origin", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccn_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccn_y", "float32")
  local output = tfa.metrics.curve_centroid_norm(graph, x, y,
    { length = 4, name = "curve_centroid_norm" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6, "curve centroid norm")
  assert_true(tfa.metrics.CurveCentroidNorm ==
    tfa.metrics.curve_centroid_norm)
end)

test("curve_bbox_area computes bounding-box area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cba_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cba_y", "float32")
  local output = tfa.metrics.curve_bbox_area(graph, x, y,
    { length = 4, name = "curve_bbox_area" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox area")
  assert_true(tfa.metrics.CurveBBoxArea == tfa.metrics.curve_bbox_area)
end)

test("curve_signed_area_regularization_loss penalizes signed area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "csar_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "csar_y", "float32")
  local output = tfa.losses.curve_signed_area_regularization_loss(graph, x, y,
    { length = 4, name = "curve_signed_area_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve signed area regularization")
  assert_true(tfa.losses.CurveSignedAreaRegularizationLoss ==
    tfa.losses.curve_signed_area_regularization_loss)
end)

test("curve_centroid_x_regularization_loss penalizes x centroid", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccxr_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccxr_y", "float32")
  local output = tfa.losses.curve_centroid_x_regularization_loss(graph, x, y,
    { length = 4, name = "curve_centroid_x_reg" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve centroid x regularization")
  assert_true(tfa.losses.CurveCentroidXRegularizationLoss ==
    tfa.losses.curve_centroid_x_regularization_loss)
end)

test("curve_centroid_y_regularization_loss penalizes y centroid", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccyr_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccyr_y", "float32")
  local output = tfa.losses.curve_centroid_y_regularization_loss(graph, x, y,
    { length = 4, name = "curve_centroid_y_reg" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve centroid y regularization")
  assert_true(tfa.losses.CurveCentroidYRegularizationLoss ==
    tfa.losses.curve_centroid_y_regularization_loss)
end)

test("curve_centroid_norm_regularization_loss penalizes centroid distance", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "ccnr_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "ccnr_y", "float32")
  local output = tfa.losses.curve_centroid_norm_regularization_loss(graph, x, y,
    { length = 4, name = "curve_centroid_norm_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.5), 1e-6,
    "curve centroid norm regularization")
  assert_true(tfa.losses.CurveCentroidNormRegularizationLoss ==
    tfa.losses.curve_centroid_norm_regularization_loss)
end)

test("curve_bbox_area_regularization_loss penalizes bounding-box area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbar_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbar_y", "float32")
  local output = tfa.losses.curve_bbox_area_regularization_loss(graph, x, y,
    { length = 4, name = "curve_bbox_area_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox area regularization")
  assert_true(tfa.losses.CurveBBoxAreaRegularizationLoss ==
    tfa.losses.curve_bbox_area_regularization_loss)
end)

test("curve_signed_area_loss measures area difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csal_x", "float32")
  local y_true = tf.constant(graph, { 0, 0, 0 }, "csal_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 0, 1 }, "csal_y_pred", "float32")
  local output = tfa.losses.curve_signed_area_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_signed_area_loss" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve signed area loss")
  assert_true(tfa.losses.CurveSignedAreaLoss ==
    tfa.losses.curve_signed_area_loss)
end)

test("curve_centroid_y_loss measures centroid y difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccyl_x", "float32")
  local y_true = tf.constant(graph, { 0, 0, 0 }, "ccyl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 0, 1 }, "ccyl_y_pred", "float32")
  local output = tfa.losses.curve_centroid_y_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_centroid_y_loss" })
  local value = run(graph, {}, output)
  near(value, 1 / 3, 1e-6, "curve centroid y loss")
  assert_true(tfa.losses.CurveCentroidYLoss ==
    tfa.losses.curve_centroid_y_loss)
end)

test("curve_centroid_norm_loss measures centroid norm difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "ccnl_x", "float32")
  local y_true = tf.constant(graph, { 0, 0, 0 }, "ccnl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 0, 1 }, "ccnl_y_pred", "float32")
  local output = tfa.losses.curve_centroid_norm_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_centroid_norm_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(10 / 9) - 1, 1e-6, "curve centroid norm loss")
  assert_true(tfa.losses.CurveCentroidNormLoss ==
    tfa.losses.curve_centroid_norm_loss)
end)

test("curve_bbox_area_loss measures bounding-box area difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbal_x", "float32")
  local y_true = tf.constant(graph, { 0, 0, 0 }, "cbal_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 0, 1 }, "cbal_y_pred", "float32")
  local output = tfa.losses.curve_bbox_area_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_area_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve bbox area loss")
  assert_true(tfa.losses.CurveBBoxAreaLoss ==
    tfa.losses.curve_bbox_area_loss)
end)

test("curve_bbox_height_loss measures bounding-box height difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbhl_x", "float32")
  local y_true = tf.constant(graph, { 0, 0, 0 }, "cbhl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 0, 1 }, "cbhl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_height_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_height_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox height loss")
  assert_true(tfa.losses.CurveBBoxHeightLoss ==
    tfa.losses.curve_bbox_height_loss)
end)

test("curve_bbox_width measures bounding-box width", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbw_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbw_y", "float32")
  local output = tfa.metrics.curve_bbox_width(graph, x, y,
    { length = 4, name = "curve_bbox_width" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox width")
  assert_true(tfa.metrics.CurveBBoxWidth == tfa.metrics.curve_bbox_width)
end)

test("curve_bbox_height measures bounding-box height", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbh_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbh_y", "float32")
  local output = tfa.metrics.curve_bbox_height(graph, x, y,
    { length = 4, name = "curve_bbox_height" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox height")
  assert_true(tfa.metrics.CurveBBoxHeight == tfa.metrics.curve_bbox_height)
end)

test("curve_bbox_perimeter measures bounding-box perimeter", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbp_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbp_y", "float32")
  local output = tfa.metrics.curve_bbox_perimeter(graph, x, y,
    { length = 4, name = "curve_bbox_perimeter" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "curve bbox perimeter")
  assert_true(tfa.metrics.CurveBBoxPerimeter ==
    tfa.metrics.curve_bbox_perimeter)
end)

test("curve_bbox_diagonal measures bounding-box diagonal", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbd_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbd_y", "float32")
  local output = tfa.metrics.curve_bbox_diagonal(graph, x, y,
    { length = 4, name = "curve_bbox_diagonal" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve bbox diagonal")
  assert_true(tfa.metrics.CurveBBoxDiagonal ==
    tfa.metrics.curve_bbox_diagonal)
end)

test("curve_bbox_aspect_ratio measures bounding-box aspect ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1, 0 }, "cbr_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1, 1 }, "cbr_y", "float32")
  local output = tfa.metrics.curve_bbox_aspect_ratio(graph, x, y,
    { length = 4, name = "curve_bbox_aspect_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox aspect ratio")
  assert_true(tfa.metrics.CurveBBoxAspectRatio ==
    tfa.metrics.curve_bbox_aspect_ratio)
end)

test("curve_bbox_width_loss measures width difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbwl_x", "float32")
  local y_true = tf.constant(graph, { 0, 1, 0 }, "cbwl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 2, 0 }, "cbwl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_width_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_width_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bbox width loss")
  assert_true(tfa.losses.CurveBBoxWidthLoss ==
    tfa.losses.curve_bbox_width_loss)
end)

test("curve_bbox_perimeter_loss measures perimeter difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbpl_x", "float32")
  local y_true = tf.constant(graph, { 0, 1, 0 }, "cbpl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 2, 0 }, "cbpl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_perimeter_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_perimeter_loss" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve bbox perimeter loss")
  assert_true(tfa.losses.CurveBBoxPerimeterLoss ==
    tfa.losses.curve_bbox_perimeter_loss)
end)

test("curve_bbox_diagonal_loss measures diagonal difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbdl_x", "float32")
  local y_true = tf.constant(graph, { 0, 1, 0 }, "cbdl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 2, 0 }, "cbdl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_diagonal_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_diagonal_loss" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(8) - math.sqrt(5), 1e-6,
    "curve bbox diagonal loss")
  assert_true(tfa.losses.CurveBBoxDiagonalLoss ==
    tfa.losses.curve_bbox_diagonal_loss)
end)

test("curve_bbox_aspect_ratio_loss measures aspect-ratio difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbrl_x", "float32")
  local y_true = tf.constant(graph, { 0, 1, 0 }, "cbrl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 2, 0 }, "cbrl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_aspect_ratio_loss(graph, x, y_true,
    y_pred, { length = 3, name = "curve_bbox_aspect_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox aspect ratio loss")
  assert_true(tfa.losses.CurveBBoxAspectRatioLoss ==
    tfa.losses.curve_bbox_aspect_ratio_loss)
end)

test("curve_bbox_center_y_loss measures vertical center difference", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cbcyl_x", "float32")
  local y_true = tf.constant(graph, { 0, 1, 0 }, "cbcyl_y_true", "float32")
  local y_pred = tf.constant(graph, { 0, 2, 0 }, "cbcyl_y_pred", "float32")
  local output = tfa.losses.curve_bbox_center_y_loss(graph, x, y_true, y_pred,
    { length = 3, name = "curve_bbox_center_y_loss" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve bbox center y loss")
  assert_true(tfa.losses.CurveBBoxCenterYLoss ==
    tfa.losses.curve_bbox_center_y_loss)
end)

test("curve_segment_length_mean averages segment lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslm_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslm_y", "float32")
  local output = tfa.metrics.curve_segment_length_mean(graph, x, y,
    { length = 3, name = "curve_segment_length_mean" })
  local value = run(graph, {}, output)
  near(value, 4.5, 1e-6, "curve segment length mean")
  assert_true(tfa.metrics.CurveSegmentLengthMean ==
    tfa.metrics.curve_segment_length_mean)
end)

test("curve_segment_length_max returns maximum segment length", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslx_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslx_y", "float32")
  local output = tfa.metrics.curve_segment_length_max(graph, x, y,
    { length = 3, name = "curve_segment_length_max" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "curve segment length max")
  assert_true(tfa.metrics.CurveSegmentLengthMax ==
    tfa.metrics.curve_segment_length_max)
end)

test("curve_segment_length_min returns minimum segment length", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csln_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csln_y", "float32")
  local output = tfa.metrics.curve_segment_length_min(graph, x, y,
    { length = 3, name = "curve_segment_length_min" })
  local value = run(graph, {}, output)
  near(value, 4, 1e-6, "curve segment length min")
  assert_true(tfa.metrics.CurveSegmentLengthMin ==
    tfa.metrics.curve_segment_length_min)
end)

test("curve_segment_length_variance measures segment spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslv_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslv_y", "float32")
  local output = tfa.metrics.curve_segment_length_variance(graph, x, y,
    { length = 3, name = "curve_segment_length_variance" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "curve segment length variance")
  assert_true(tfa.metrics.CurveSegmentLengthVariance ==
    tfa.metrics.curve_segment_length_variance)
end)

test("curve_segment_length_std measures segment standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csls_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csls_y", "float32")
  local output = tfa.metrics.curve_segment_length_std(graph, x, y,
    { length = 3, name = "curve_segment_length_std" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve segment length std")
  assert_true(tfa.metrics.CurveSegmentLengthStd ==
    tfa.metrics.curve_segment_length_std)
end)

test("curve_segment_length_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslml_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslml_y", "float32")
  local output = tfa.losses.curve_segment_length_mean_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length mean loss")
  assert_true(tfa.losses.CurveSegmentLengthMeanLoss ==
    tfa.losses.curve_segment_length_mean_loss)
end)

test("curve_segment_length_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslxl_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslxl_y", "float32")
  local output = tfa.losses.curve_segment_length_max_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length max loss")
  assert_true(tfa.losses.CurveSegmentLengthMaxLoss ==
    tfa.losses.curve_segment_length_max_loss)
end)

test("curve_segment_length_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslnl_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslnl_y", "float32")
  local output = tfa.losses.curve_segment_length_min_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length min loss")
  assert_true(tfa.losses.CurveSegmentLengthMinLoss ==
    tfa.losses.curve_segment_length_min_loss)
end)

test("curve_segment_length_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslvl_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslvl_y", "float32")
  local output = tfa.losses.curve_segment_length_variance_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length variance loss")
  assert_true(tfa.losses.CurveSegmentLengthVarianceLoss ==
    tfa.losses.curve_segment_length_variance_loss)
end)

test("curve_segment_length_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslsl_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslsl_y", "float32")
  local output = tfa.losses.curve_segment_length_std_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length std loss")
  assert_true(tfa.losses.CurveSegmentLengthStdLoss ==
    tfa.losses.curve_segment_length_std_loss)
end)

test("curve_segment_length_l1_regularization_loss averages lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csll1_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csll1_y", "float32")
  local output = tfa.losses.curve_segment_length_l1_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_length_l1_reg" })
  local value = run(graph, {}, output)
  near(value, 4.5, 1e-6, "curve segment length L1 regularization")
  assert_true(tfa.losses.CurveSegmentLengthL1RegularizationLoss ==
    tfa.losses.curve_segment_length_l1_regularization_loss)
end)

test("curve_segment_length_l2_regularization_loss averages squared lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csll2_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csll2_y", "float32")
  local output = tfa.losses.curve_segment_length_l2_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_length_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 20.5, 1e-6, "curve segment length L2 regularization")
  assert_true(tfa.losses.CurveSegmentLengthL2RegularizationLoss ==
    tfa.losses.curve_segment_length_l2_regularization_loss)
end)

test("curve_segment_length_euclidean_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csleu_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csleu_y", "float32")
  local output = tfa.losses.curve_segment_length_euclidean_regularization_loss(
    graph, x, y, { length = 3, name = "curve_segment_length_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(41), 1e-6,
    "curve segment length Euclidean regularization")
  assert_true(tfa.losses.CurveSegmentLengthEuclideanRegularizationLoss ==
    tfa.losses.curve_segment_length_euclidean_regularization_loss)
end)

test("curve_segment_length_max_regularization_loss returns maximum length", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslmx_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslmx_y", "float32")
  local output = tfa.losses.curve_segment_length_max_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_length_max_reg" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "curve segment length max regularization")
  assert_true(tfa.losses.CurveSegmentLengthMaxRegularizationLoss ==
    tfa.losses.curve_segment_length_max_regularization_loss)
end)

test("curve_segment_length_range_regularization_loss measures range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslrg_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslrg_y", "float32")
  local output = tfa.losses.curve_segment_length_range_regularization_loss(
    graph, x, y, { length = 3, name = "curve_segment_length_range_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve segment length range regularization")
  assert_true(tfa.losses.CurveSegmentLengthRangeRegularizationLoss ==
    tfa.losses.curve_segment_length_range_regularization_loss)
end)

test("curve_segment_length_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslhuber_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslhuber_y", "float32")
  local output = tfa.losses.curve_segment_length_huber_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length Huber loss")
  assert_true(tfa.losses.CurveSegmentLengthHuberLoss ==
    tfa.losses.curve_segment_length_huber_loss)
end)

test("curve_segment_length_pseudo_huber_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslphuber_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslphuber_y", "float32")
  local output = tfa.losses.curve_segment_length_pseudo_huber_loss(graph, x, y,
    y, { length = 3, name = "curve_segment_length_pseudo_huber_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length pseudo-Huber loss")
  assert_true(tfa.losses.CurveSegmentLengthPseudoHuberLoss ==
    tfa.losses.curve_segment_length_pseudo_huber_loss)
end)

test("curve_segment_length_log_cosh_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "csllogcosh_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "csllogcosh_y", "float32")
  local output = tfa.losses.curve_segment_length_log_cosh_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_log_cosh_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length log-cosh loss")
  assert_true(tfa.losses.CurveSegmentLengthLogCoshLoss ==
    tfa.losses.curve_segment_length_log_cosh_loss)
end)

test("curve_segment_length_charbonnier_loss is zero for equal curves with zero epsilon", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslcharb_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslcharb_y", "float32")
  local output = tfa.losses.curve_segment_length_charbonnier_loss(graph, x, y,
    y, { length = 3, epsilon = 0,
      name = "curve_segment_length_charbonnier_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length Charbonnier loss")
  assert_true(tfa.losses.CurveSegmentLengthCharbonnierLoss ==
    tfa.losses.curve_segment_length_charbonnier_loss)
end)

test("curve_segment_length_pinball_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslpinball_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslpinball_y", "float32")
  local output = tfa.losses.curve_segment_length_pinball_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_length_pinball_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length pinball loss")
  assert_true(tfa.losses.CurveSegmentLengthPinballLoss ==
    tfa.losses.curve_segment_length_pinball_loss)
end)

test("curve_segment_length_range measures length range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslrg2_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslrg2_y", "float32")
  local output = tfa.metrics.curve_segment_length_range(graph, x, y,
    { length = 3, name = "curve_segment_length_range" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve segment length range")
  assert_true(tfa.metrics.CurveSegmentLengthRange ==
    tfa.metrics.curve_segment_length_range)
end)

test("curve_segment_length_ratio compares max and min lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslr_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslr_y", "float32")
  local output = tfa.metrics.curve_segment_length_ratio(graph, x, y,
    { length = 3, name = "curve_segment_length_ratio" })
  local value = run(graph, {}, output)
  near(value, 1.25, 1e-6, "curve segment length ratio")
  assert_true(tfa.metrics.CurveSegmentLengthRatio ==
    tfa.metrics.curve_segment_length_ratio)
end)

test("curve_segment_length_cv measures coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslcv_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslcv_y", "float32")
  local output = tfa.metrics.curve_segment_length_cv(graph, x, y,
    { length = 3, name = "curve_segment_length_cv" })
  local value = run(graph, {}, output)
  near(value, 1 / 9, 1e-6, "curve segment length CV")
  assert_true(tfa.metrics.CurveSegmentLengthCV ==
    tfa.metrics.curve_segment_length_cv)
end)

test("curve_segment_length_energy averages squared lengths", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslen_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslen_y", "float32")
  local output = tfa.metrics.curve_segment_length_energy(graph, x, y,
    { length = 3, name = "curve_segment_length_energy" })
  local value = run(graph, {}, output)
  near(value, 20.5, 1e-6, "curve segment length energy")
  assert_true(tfa.metrics.CurveSegmentLengthEnergy ==
    tfa.metrics.curve_segment_length_energy)
end)

test("curve_segment_length_mad measures mean absolute deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 3, 3 }, "cslmd_x", "float32")
  local y = tf.constant(graph, { 0, 4, 0 }, "cslmd_y", "float32")
  local output = tfa.metrics.curve_segment_length_mad(graph, x, y,
    { length = 3, name = "curve_segment_length_mad" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve segment length MAD")
  assert_true(tfa.metrics.CurveSegmentLengthMAD ==
    tfa.metrics.curve_segment_length_mad)
end)

test("curve_curvature_variance measures curvature spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccv_y", "float32")
  local output = tfa.metrics.curve_curvature_variance(graph, x, y,
    { length = 4, name = "curve_curvature_variance" })
  local value = run(graph, {}, output)
  near(value, 0.25, 1e-6, "curve curvature variance")
  assert_true(tfa.metrics.CurveCurvatureVariance ==
    tfa.metrics.curve_curvature_variance)
end)

test("curve_curvature_range measures curvature span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccrg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccrg_y", "float32")
  local output = tfa.metrics.curve_curvature_range(graph, x, y,
    { length = 4, name = "curve_curvature_range" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve curvature range")
  assert_true(tfa.metrics.CurveCurvatureRange ==
    tfa.metrics.curve_curvature_range)
end)

test("curve_curvature_absolute_mean averages absolute curvature", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccam_y", "float32")
  local output = tfa.metrics.curve_curvature_absolute_mean(graph, x, y,
    { length = 4, name = "curve_curvature_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, 2.5, 1e-6, "curve curvature absolute mean")
  assert_true(tfa.metrics.CurveCurvatureAbsoluteMean ==
    tfa.metrics.curve_curvature_absolute_mean)
end)

test("curve_curvature_energy averages squared curvature", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccen_y", "float32")
  local output = tfa.metrics.curve_curvature_energy(graph, x, y,
    { length = 4, name = "curve_curvature_energy" })
  local value = run(graph, {}, output)
  near(value, 6.5, 1e-6, "curve curvature energy")
  assert_true(tfa.metrics.CurveCurvatureEnergy ==
    tfa.metrics.curve_curvature_energy)
end)

test("curve_curvature_mad measures mean absolute curvature deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccmd_y", "float32")
  local output = tfa.metrics.curve_curvature_mad(graph, x, y,
    { length = 4, name = "curve_curvature_mad" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve curvature MAD")
  assert_true(tfa.metrics.CurveCurvatureMAD ==
    tfa.metrics.curve_curvature_mad)
end)

test("curve_curvature_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccml_y", "float32")
  local output = tfa.losses.curve_curvature_mean_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature mean loss")
  assert_true(tfa.losses.CurveCurvatureMeanLoss ==
    tfa.losses.curve_curvature_mean_loss)
end)

test("curve_curvature_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccxl_y", "float32")
  local output = tfa.losses.curve_curvature_max_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature max loss")
  assert_true(tfa.losses.CurveCurvatureMaxLoss ==
    tfa.losses.curve_curvature_max_loss)
end)

test("curve_curvature_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccnl_y", "float32")
  local output = tfa.losses.curve_curvature_min_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature min loss")
  assert_true(tfa.losses.CurveCurvatureMinLoss ==
    tfa.losses.curve_curvature_min_loss)
end)

test("curve_curvature_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccvl_y", "float32")
  local output = tfa.losses.curve_curvature_variance_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature variance loss")
  assert_true(tfa.losses.CurveCurvatureVarianceLoss ==
    tfa.losses.curve_curvature_variance_loss)
end)

test("curve_curvature_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccsl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "ccsl_y", "float32")
  local output = tfa.losses.curve_curvature_std_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature std loss")
  assert_true(tfa.losses.CurveCurvatureStdLoss ==
    tfa.losses.curve_curvature_std_loss)
end)

test("curve_slope_range measures slope span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csrg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csrg_y", "float32")
  local output = tfa.metrics.curve_slope_range(graph, x, y,
    { length = 4, name = "curve_slope_range" })
  local value = run(graph, {}, output)
  near(value, 5, 1e-6, "curve slope range")
  assert_true(tfa.metrics.CurveSlopeRange == tfa.metrics.curve_slope_range)
end)

test("curve_slope_absolute_mean averages absolute slopes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csam_y", "float32")
  local output = tfa.metrics.curve_slope_absolute_mean(graph, x, y,
    { length = 4, name = "curve_slope_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, 10 / 3, 1e-6, "curve slope absolute mean")
  assert_true(tfa.metrics.CurveSlopeAbsoluteMean ==
    tfa.metrics.curve_slope_absolute_mean)
end)

test("curve_slope_energy averages squared slopes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csen_y", "float32")
  local output = tfa.metrics.curve_slope_energy(graph, x, y,
    { length = 4, name = "curve_slope_energy" })
  local value = run(graph, {}, output)
  near(value, 46 / 3, 1e-6, "curve slope energy")
  assert_true(tfa.metrics.CurveSlopeEnergy == tfa.metrics.curve_slope_energy)
end)

test("curve_slope_mad measures mean absolute slope deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csmd_y", "float32")
  local output = tfa.metrics.curve_slope_mad(graph, x, y,
    { length = 4, name = "curve_slope_mad" })
  local value = run(graph, {}, output)
  near(value, 16 / 9, 1e-6, "curve slope MAD")
  assert_true(tfa.metrics.CurveSlopeMAD == tfa.metrics.curve_slope_mad)
end)

test("curve_slope_cv measures slope coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cscv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "cscv_y", "float32")
  local output = tfa.metrics.curve_slope_cv(graph, x, y,
    { length = 4, name = "curve_slope_cv" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(38) / 10, 1e-6, "curve slope CV")
  assert_true(tfa.metrics.CurveSlopeCV == tfa.metrics.curve_slope_cv)
end)

test("curve_slope_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csml_y", "float32")
  local output = tfa.losses.curve_slope_mean_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope mean loss")
  assert_true(tfa.losses.CurveSlopeMeanLoss ==
    tfa.losses.curve_slope_mean_loss)
end)

test("curve_slope_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csxl_y", "float32")
  local output = tfa.losses.curve_slope_max_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope max loss")
  assert_true(tfa.losses.CurveSlopeMaxLoss == tfa.losses.curve_slope_max_loss)
end)

test("curve_slope_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csnl_y", "float32")
  local output = tfa.losses.curve_slope_min_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope min loss")
  assert_true(tfa.losses.CurveSlopeMinLoss == tfa.losses.curve_slope_min_loss)
end)

test("curve_slope_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "csvl_y", "float32")
  local output = tfa.losses.curve_slope_variance_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope variance loss")
  assert_true(tfa.losses.CurveSlopeVarianceLoss ==
    tfa.losses.curve_slope_variance_loss)
end)

test("curve_slope_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cssl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 4, 10 }, "cssl_y", "float32")
  local output = tfa.losses.curve_slope_std_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope std loss")
  assert_true(tfa.losses.CurveSlopeStdLoss == tfa.losses.curve_slope_std_loss)
end)

test("curve_turning_angle_mean averages turning angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctam_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctam_y", "float32")
  local output = tfa.metrics.curve_turning_angle_mean(graph, x, y,
    { length = 3, name = "curve_turning_angle_mean" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve turning angle mean")
  assert_true(tfa.metrics.CurveTurningAngleMean ==
    tfa.metrics.curve_turning_angle_mean)
end)

test("curve_turning_angle_max returns maximum turning angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctx_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctx_y", "float32")
  local output = tfa.metrics.curve_turning_angle_max(graph, x, y,
    { length = 3, name = "curve_turning_angle_max" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve turning angle max")
  assert_true(tfa.metrics.CurveTurningAngleMax ==
    tfa.metrics.curve_turning_angle_max)
end)

test("curve_turning_angle_sum sums turning angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "cts_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "cts_y", "float32")
  local output = tfa.metrics.curve_turning_angle_sum(graph, x, y,
    { length = 3, name = "curve_turning_angle_sum" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve turning angle sum")
  assert_true(tfa.metrics.CurveTurningAngleSum ==
    tfa.metrics.curve_turning_angle_sum)
end)

test("curve_turning_angle_variance is zero for equal angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctv_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctv_y", "float32")
  local output = tfa.metrics.curve_turning_angle_variance(graph, x, y,
    { length = 3, name = "curve_turning_angle_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle variance")
  assert_true(tfa.metrics.CurveTurningAngleVariance ==
    tfa.metrics.curve_turning_angle_variance)
end)

test("curve_turning_angle_std is zero for equal angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctsd_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctsd_y", "float32")
  local output = tfa.metrics.curve_turning_angle_std(graph, x, y,
    { length = 3, name = "curve_turning_angle_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle std")
  assert_true(tfa.metrics.CurveTurningAngleStd ==
    tfa.metrics.curve_turning_angle_std)
end)

test("curve_turning_angle_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctaml_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctaml_y", "float32")
  local output = tfa.losses.curve_turning_angle_mean_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle mean loss")
  assert_true(tfa.losses.CurveTurningAngleMeanLoss ==
    tfa.losses.curve_turning_angle_mean_loss)
end)

test("curve_turning_angle_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctxl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctxl_y", "float32")
  local output = tfa.losses.curve_turning_angle_max_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle max loss")
  assert_true(tfa.losses.CurveTurningAngleMaxLoss ==
    tfa.losses.curve_turning_angle_max_loss)
end)

test("curve_turning_angle_sum_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctsl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctsl_y", "float32")
  local output = tfa.losses.curve_turning_angle_sum_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_sum_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle sum loss")
  assert_true(tfa.losses.CurveTurningAngleSumLoss ==
    tfa.losses.curve_turning_angle_sum_loss)
end)

test("curve_turning_angle_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctvl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctvl_y", "float32")
  local output = tfa.losses.curve_turning_angle_variance_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle variance loss")
  assert_true(tfa.losses.CurveTurningAngleVarianceLoss ==
    tfa.losses.curve_turning_angle_variance_loss)
end)

test("curve_turning_angle_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctsl2_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctsl2_y", "float32")
  local output = tfa.losses.curve_turning_angle_std_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle std loss")
  assert_true(tfa.losses.CurveTurningAngleStdLoss ==
    tfa.losses.curve_turning_angle_std_loss)
end)

test("curve_turning_angle_min returns minimum turning angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctmin_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctmin_y", "float32")
  local output = tfa.metrics.curve_turning_angle_min(graph, x, y,
    { length = 3, name = "curve_turning_angle_min" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve turning angle min")
  assert_true(tfa.metrics.CurveTurningAngleMin ==
    tfa.metrics.curve_turning_angle_min)
end)

test("curve_turning_angle_energy averages squared angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "cten_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "cten_y", "float32")
  local output = tfa.metrics.curve_turning_angle_energy(graph, x, y,
    { length = 3, name = "curve_turning_angle_energy" })
  local value = run(graph, {}, output)
  near(value, math.pi * math.pi / 4, 1e-6, "curve turning angle energy")
  assert_true(tfa.metrics.CurveTurningAngleEnergy ==
    tfa.metrics.curve_turning_angle_energy)
end)

test("curve_turning_angle_mad is zero for single angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctmd_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctmd_y", "float32")
  local output = tfa.metrics.curve_turning_angle_mad(graph, x, y,
    { length = 3, name = "curve_turning_angle_mad" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle MAD")
  assert_true(tfa.metrics.CurveTurningAngleMAD ==
    tfa.metrics.curve_turning_angle_mad)
end)

test("curve_turning_angle_cv is zero for single angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctcv_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctcv_y", "float32")
  local output = tfa.metrics.curve_turning_angle_cv(graph, x, y,
    { length = 3, name = "curve_turning_angle_cv" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle CV")
  assert_true(tfa.metrics.CurveTurningAngleCV ==
    tfa.metrics.curve_turning_angle_cv)
end)

test("curve_turning_angle_range is zero for single angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctrng_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctrng_y", "float32")
  local output = tfa.metrics.curve_turning_angle_range(graph, x, y,
    { length = 3, name = "curve_turning_angle_range" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle range")
  assert_true(tfa.metrics.CurveTurningAngleRange ==
    tfa.metrics.curve_turning_angle_range)
end)

test("curve_turning_angle_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctminl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctminl_y", "float32")
  local output = tfa.losses.curve_turning_angle_min_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle min loss")
  assert_true(tfa.losses.CurveTurningAngleMinLoss ==
    tfa.losses.curve_turning_angle_min_loss)
end)

test("curve_turning_angle_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctenl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctenl_y", "float32")
  local output = tfa.losses.curve_turning_angle_energy_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle energy loss")
  assert_true(tfa.losses.CurveTurningAngleEnergyLoss ==
    tfa.losses.curve_turning_angle_energy_loss)
end)

test("curve_turning_angle_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctmdl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctmdl_y", "float32")
  local output = tfa.losses.curve_turning_angle_mad_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle MAD loss")
  assert_true(tfa.losses.CurveTurningAngleMADLoss ==
    tfa.losses.curve_turning_angle_mad_loss)
end)

test("curve_turning_angle_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctcvl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctcvl_y", "float32")
  local output = tfa.losses.curve_turning_angle_cv_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle CV loss")
  assert_true(tfa.losses.CurveTurningAngleCVLoss ==
    tfa.losses.curve_turning_angle_cv_loss)
end)

test("curve_turning_angle_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "ctrngl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "ctrngl_y", "float32")
  local output = tfa.losses.curve_turning_angle_range_loss(graph, x, y, y,
    { length = 3, name = "curve_turning_angle_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle range loss")
  assert_true(tfa.losses.CurveTurningAngleRangeLoss ==
    tfa.losses.curve_turning_angle_range_loss)
end)

test("curve_segment_angle_mean averages segment orientations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csam2_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csam2_y", "float32")
  local output = tfa.metrics.curve_segment_angle_mean(graph, x, y,
    { length = 3, name = "curve_segment_angle_mean" })
  local value = run(graph, {}, output)
  near(value, math.pi / 4, 1e-6, "curve segment angle mean")
  assert_true(tfa.metrics.CurveSegmentAngleMean ==
    tfa.metrics.curve_segment_angle_mean)
end)

test("curve_segment_angle_max returns maximum segment orientation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csax_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csax_y", "float32")
  local output = tfa.metrics.curve_segment_angle_max(graph, x, y,
    { length = 3, name = "curve_segment_angle_max" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve segment angle max")
  assert_true(tfa.metrics.CurveSegmentAngleMax ==
    tfa.metrics.curve_segment_angle_max)
end)

test("curve_segment_angle_min returns minimum segment orientation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csamin_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csamin_y", "float32")
  local output = tfa.metrics.curve_segment_angle_min(graph, x, y,
    { length = 3, name = "curve_segment_angle_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle min")
  assert_true(tfa.metrics.CurveSegmentAngleMin ==
    tfa.metrics.curve_segment_angle_min)
end)

test("curve_segment_angle_variance measures orientation spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csav_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csav_y", "float32")
  local output = tfa.metrics.curve_segment_angle_variance(graph, x, y,
    { length = 3, name = "curve_segment_angle_variance" })
  local value = run(graph, {}, output)
  near(value, math.pi * math.pi / 16, 1e-6, "curve segment angle variance")
  assert_true(tfa.metrics.CurveSegmentAngleVariance ==
    tfa.metrics.curve_segment_angle_variance)
end)

test("curve_segment_angle_std measures orientation standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csas_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csas_y", "float32")
  local output = tfa.metrics.curve_segment_angle_std(graph, x, y,
    { length = 3, name = "curve_segment_angle_std" })
  local value = run(graph, {}, output)
  near(value, math.pi / 4, 1e-6, "curve segment angle std")
  assert_true(tfa.metrics.CurveSegmentAngleStd ==
    tfa.metrics.curve_segment_angle_std)
end)

test("curve_segment_angle_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaml_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaml_y", "float32")
  local output = tfa.losses.curve_segment_angle_mean_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle mean loss")
  assert_true(tfa.losses.CurveSegmentAngleMeanLoss ==
    tfa.losses.curve_segment_angle_mean_loss)
end)

test("curve_segment_angle_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaxl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaxl_y", "float32")
  local output = tfa.losses.curve_segment_angle_max_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle max loss")
  assert_true(tfa.losses.CurveSegmentAngleMaxLoss ==
    tfa.losses.curve_segment_angle_max_loss)
end)

test("curve_segment_angle_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaminl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaminl_y", "float32")
  local output = tfa.losses.curve_segment_angle_min_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle min loss")
  assert_true(tfa.losses.CurveSegmentAngleMinLoss ==
    tfa.losses.curve_segment_angle_min_loss)
end)

test("curve_segment_angle_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csavl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csavl_y", "float32")
  local output = tfa.losses.curve_segment_angle_variance_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle variance loss")
  assert_true(tfa.losses.CurveSegmentAngleVarianceLoss ==
    tfa.losses.curve_segment_angle_variance_loss)
end)

test("curve_segment_angle_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csasl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csasl_y", "float32")
  local output = tfa.losses.curve_segment_angle_std_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle std loss")
  assert_true(tfa.losses.CurveSegmentAngleStdLoss ==
    tfa.losses.curve_segment_angle_std_loss)
end)

test("curve_segment_angle_range measures orientation span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csarg_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csarg_y", "float32")
  local output = tfa.metrics.curve_segment_angle_range(graph, x, y,
    { length = 3, name = "curve_segment_angle_range" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6, "curve segment angle range")
  assert_true(tfa.metrics.CurveSegmentAngleRange ==
    tfa.metrics.curve_segment_angle_range)
end)

test("curve_segment_angle_energy averages squared orientations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaen_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaen_y", "float32")
  local output = tfa.metrics.curve_segment_angle_energy(graph, x, y,
    { length = 3, name = "curve_segment_angle_energy" })
  local value = run(graph, {}, output)
  near(value, math.pi * math.pi / 8, 1e-6, "curve segment angle energy")
  assert_true(tfa.metrics.CurveSegmentAngleEnergy ==
    tfa.metrics.curve_segment_angle_energy)
end)

test("curve_segment_angle_mad measures mean absolute deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csamd_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csamd_y", "float32")
  local output = tfa.metrics.curve_segment_angle_mad(graph, x, y,
    { length = 3, name = "curve_segment_angle_mad" })
  local value = run(graph, {}, output)
  near(value, math.pi / 4, 1e-6, "curve segment angle MAD")
  assert_true(tfa.metrics.CurveSegmentAngleMAD ==
    tfa.metrics.curve_segment_angle_mad)
end)

test("curve_segment_angle_cv measures orientation coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csacv_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csacv_y", "float32")
  local output = tfa.metrics.curve_segment_angle_cv(graph, x, y,
    { length = 3, name = "curve_segment_angle_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve segment angle CV")
  assert_true(tfa.metrics.CurveSegmentAngleCV ==
    tfa.metrics.curve_segment_angle_cv)
end)

test("curve_segment_angle_absolute_mean averages absolute orientations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaam_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaam_y", "float32")
  local output = tfa.metrics.curve_segment_angle_absolute_mean(graph, x, y,
    { length = 3, name = "curve_segment_angle_absolute_mean" })
  local value = run(graph, {}, output)
  near(value, math.pi / 4, 1e-6, "curve segment angle absolute mean")
  assert_true(tfa.metrics.CurveSegmentAngleAbsoluteMean ==
    tfa.metrics.curve_segment_angle_absolute_mean)
end)

test("curve_segment_angle_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csargl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csargl_y", "float32")
  local output = tfa.losses.curve_segment_angle_range_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle range loss")
  assert_true(tfa.losses.CurveSegmentAngleRangeLoss ==
    tfa.losses.curve_segment_angle_range_loss)
end)

test("curve_segment_angle_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaenl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaenl_y", "float32")
  local output = tfa.losses.curve_segment_angle_energy_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle energy loss")
  assert_true(tfa.losses.CurveSegmentAngleEnergyLoss ==
    tfa.losses.curve_segment_angle_energy_loss)
end)

test("curve_segment_angle_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csamdl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csamdl_y", "float32")
  local output = tfa.losses.curve_segment_angle_mad_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle MAD loss")
  assert_true(tfa.losses.CurveSegmentAngleMADLoss ==
    tfa.losses.curve_segment_angle_mad_loss)
end)

test("curve_segment_angle_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csacvl_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csacvl_y", "float32")
  local output = tfa.losses.curve_segment_angle_cv_loss(graph, x, y, y,
    { length = 3, name = "curve_segment_angle_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle CV loss")
  assert_true(tfa.losses.CurveSegmentAngleCVLoss ==
    tfa.losses.curve_segment_angle_cv_loss)
end)

test("curve_segment_angle_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaaml_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaaml_y", "float32")
  local output = tfa.losses.curve_segment_angle_absolute_mean_loss(graph, x, y,
    y, { length = 3, name = "curve_segment_angle_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment angle absolute mean loss")
  assert_true(tfa.losses.CurveSegmentAngleAbsoluteMeanLoss ==
    tfa.losses.curve_segment_angle_absolute_mean_loss)
end)

test("curve_segment_angle_l1_regularization_loss averages absolute angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csal1_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csal1_y", "float32")
  local output = tfa.losses.curve_segment_angle_l1_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_angle_l1_reg" })
  local value = run(graph, {}, output)
  near(value, math.pi / 4, 1e-6,
    "curve segment angle L1 regularization")
  assert_true(tfa.losses.CurveSegmentAngleL1RegularizationLoss ==
    tfa.losses.curve_segment_angle_l1_regularization_loss)
end)

test("curve_segment_angle_l2_regularization_loss averages squared angles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csal2_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csal2_y", "float32")
  local output = tfa.losses.curve_segment_angle_l2_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_angle_l2_reg" })
  local value = run(graph, {}, output)
  near(value, math.pi * math.pi / 8, 1e-6,
    "curve segment angle L2 regularization")
  assert_true(tfa.losses.CurveSegmentAngleL2RegularizationLoss ==
    tfa.losses.curve_segment_angle_l2_regularization_loss)
end)

test("curve_segment_angle_euclidean_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csaeu_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csaeu_y", "float32")
  local output =
    tfa.losses.curve_segment_angle_euclidean_regularization_loss(graph, x, y,
      { length = 3, name = "curve_segment_angle_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6,
    "curve segment angle Euclidean regularization")
  assert_true(tfa.losses.CurveSegmentAngleEuclideanRegularizationLoss ==
    tfa.losses.curve_segment_angle_euclidean_regularization_loss)
end)

test("curve_segment_angle_max_regularization_loss returns maximum absolute angle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csamx_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csamx_y", "float32")
  local output = tfa.losses.curve_segment_angle_max_regularization_loss(graph,
    x, y, { length = 3, name = "curve_segment_angle_max_reg" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6,
    "curve segment angle max regularization")
  assert_true(tfa.losses.CurveSegmentAngleMaxRegularizationLoss ==
    tfa.losses.curve_segment_angle_max_regularization_loss)
end)

test("curve_segment_angle_range_regularization_loss measures angle range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 1 }, "csarg2_x", "float32")
  local y = tf.constant(graph, { 0, 0, 1 }, "csarg2_y", "float32")
  local output = tfa.losses.curve_segment_angle_range_regularization_loss(
    graph, x, y, { length = 3, name = "curve_segment_angle_range_reg" })
  local value = run(graph, {}, output)
  near(value, math.pi / 2, 1e-6,
    "curve segment angle range regularization")
  assert_true(tfa.losses.CurveSegmentAngleRangeRegularizationLoss ==
    tfa.losses.curve_segment_angle_range_regularization_loss)
end)

test("curve_speed_mean averages segment speeds", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspm_y", "float32")
  local output = tfa.metrics.curve_speed_mean(graph, x, y,
    { length = 3, name = "curve_speed_mean" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve speed mean")
  assert_true(tfa.metrics.CurveSpeedMean == tfa.metrics.curve_speed_mean)
end)

test("curve_speed_max returns maximum segment speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspx_y", "float32")
  local output = tfa.metrics.curve_speed_max(graph, x, y,
    { length = 3, name = "curve_speed_max" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve speed max")
  assert_true(tfa.metrics.CurveSpeedMax == tfa.metrics.curve_speed_max)
end)

test("curve_speed_min returns minimum segment speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspn_y", "float32")
  local output = tfa.metrics.curve_speed_min(graph, x, y,
    { length = 3, name = "curve_speed_min" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve speed min")
  assert_true(tfa.metrics.CurveSpeedMin == tfa.metrics.curve_speed_min)
end)

test("curve_speed_variance is zero for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspv_y", "float32")
  local output = tfa.metrics.curve_speed_variance(graph, x, y,
    { length = 3, name = "curve_speed_variance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed variance")
  assert_true(tfa.metrics.CurveSpeedVariance ==
    tfa.metrics.curve_speed_variance)
end)

test("curve_speed_std is zero for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csps_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csps_y", "float32")
  local output = tfa.metrics.curve_speed_std(graph, x, y,
    { length = 3, name = "curve_speed_std" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed std")
  assert_true(tfa.metrics.CurveSpeedStd == tfa.metrics.curve_speed_std)
end)

test("curve_speed_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspml_y", "float32")
  local output = tfa.losses.curve_speed_mean_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed mean loss")
  assert_true(tfa.losses.CurveSpeedMeanLoss ==
    tfa.losses.curve_speed_mean_loss)
end)

test("curve_speed_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspxl_y", "float32")
  local output = tfa.losses.curve_speed_max_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed max loss")
  assert_true(tfa.losses.CurveSpeedMaxLoss == tfa.losses.curve_speed_max_loss)
end)

test("curve_speed_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspnl_y", "float32")
  local output = tfa.losses.curve_speed_min_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed min loss")
  assert_true(tfa.losses.CurveSpeedMinLoss == tfa.losses.curve_speed_min_loss)
end)

test("curve_speed_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspvl_y", "float32")
  local output = tfa.losses.curve_speed_variance_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed variance loss")
  assert_true(tfa.losses.CurveSpeedVarianceLoss ==
    tfa.losses.curve_speed_variance_loss)
end)

test("curve_speed_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspsl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspsl_y", "float32")
  local output = tfa.losses.curve_speed_std_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed std loss")
  assert_true(tfa.losses.CurveSpeedStdLoss == tfa.losses.curve_speed_std_loss)
end)

test("curve_speed_l1_regularization_loss averages speeds", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspl1_y", "float32")
  local output = tfa.losses.curve_speed_l1_regularization_loss(graph, x, y,
    { length = 3, name = "curve_speed_l1_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve speed L1 regularization")
  assert_true(tfa.losses.CurveSpeedL1RegularizationLoss ==
    tfa.losses.curve_speed_l1_regularization_loss)
end)

test("curve_speed_l2_regularization_loss averages squared speeds", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspl2_y", "float32")
  local output = tfa.losses.curve_speed_l2_regularization_loss(graph, x, y,
    { length = 3, name = "curve_speed_l2_reg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve speed L2 regularization")
  assert_true(tfa.losses.CurveSpeedL2RegularizationLoss ==
    tfa.losses.curve_speed_l2_regularization_loss)
end)

test("curve_speed_euclidean_regularization_loss computes speed norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspeu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspeu_y", "float32")
  local output = tfa.losses.curve_speed_euclidean_regularization_loss(graph, x,
    y, { length = 3, name = "curve_speed_euclidean_reg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve speed Euclidean regularization")
  assert_true(tfa.losses.CurveSpeedEuclideanRegularizationLoss ==
    tfa.losses.curve_speed_euclidean_regularization_loss)
end)

test("curve_speed_max_regularization_loss returns maximum speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspmx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspmx_y", "float32")
  local output = tfa.losses.curve_speed_max_regularization_loss(graph, x, y,
    { length = 3, name = "curve_speed_max_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(2), 1e-6, "curve speed max regularization")
  assert_true(tfa.losses.CurveSpeedMaxRegularizationLoss ==
    tfa.losses.curve_speed_max_regularization_loss)
end)

test("curve_speed_range_regularization_loss measures speed range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csprg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csprg_y", "float32")
  local output = tfa.losses.curve_speed_range_regularization_loss(graph, x, y,
    { length = 3, name = "curve_speed_range_reg" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed range regularization")
  assert_true(tfa.losses.CurveSpeedRangeRegularizationLoss ==
    tfa.losses.curve_speed_range_regularization_loss)
end)

test("curve_speed_range is zero for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csprng_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csprng_y", "float32")
  local output = tfa.metrics.curve_speed_range(graph, x, y,
    { length = 3, name = "curve_speed_range" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed range")
  assert_true(tfa.metrics.CurveSpeedRange == tfa.metrics.curve_speed_range)
end)

test("curve_speed_energy averages squared speeds", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspen_y", "float32")
  local output = tfa.metrics.curve_speed_energy(graph, x, y,
    { length = 3, name = "curve_speed_energy" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve speed energy")
  assert_true(tfa.metrics.CurveSpeedEnergy == tfa.metrics.curve_speed_energy)
end)

test("curve_speed_mad is zero for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspmd_y", "float32")
  local output = tfa.metrics.curve_speed_mad(graph, x, y,
    { length = 3, name = "curve_speed_mad" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed MAD")
  assert_true(tfa.metrics.CurveSpeedMAD == tfa.metrics.curve_speed_mad)
end)

test("curve_speed_cv is zero for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspcv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspcv_y", "float32")
  local output = tfa.metrics.curve_speed_cv(graph, x, y,
    { length = 3, name = "curve_speed_cv" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed CV")
  assert_true(tfa.metrics.CurveSpeedCV == tfa.metrics.curve_speed_cv)
end)

test("curve_speed_ratio is one for constant speed", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspra_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspra_y", "float32")
  local output = tfa.metrics.curve_speed_ratio(graph, x, y,
    { length = 3, name = "curve_speed_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve speed ratio")
  assert_true(tfa.metrics.CurveSpeedRatio == tfa.metrics.curve_speed_ratio)
end)

test("curve_speed_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "csprngl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "csprngl_y", "float32")
  local output = tfa.losses.curve_speed_range_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed range loss")
  assert_true(tfa.losses.CurveSpeedRangeLoss ==
    tfa.losses.curve_speed_range_loss)
end)

test("curve_speed_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspenl_y", "float32")
  local output = tfa.losses.curve_speed_energy_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed energy loss")
  assert_true(tfa.losses.CurveSpeedEnergyLoss ==
    tfa.losses.curve_speed_energy_loss)
end)

test("curve_speed_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspmdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspmdl_y", "float32")
  local output = tfa.losses.curve_speed_mad_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed MAD loss")
  assert_true(tfa.losses.CurveSpeedMADLoss ==
    tfa.losses.curve_speed_mad_loss)
end)

test("curve_speed_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cspcvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cspcvl_y", "float32")
  local output = tfa.losses.curve_speed_cv_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed CV loss")
  assert_true(tfa.losses.CurveSpeedCVLoss == tfa.losses.curve_speed_cv_loss)
end)

test("curve_speed_ratio_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2 }, "cscpral_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2 }, "cscpral_y", "float32")
  local output = tfa.losses.curve_speed_ratio_loss(graph, x, y, y,
    { length = 3, name = "curve_speed_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed ratio loss")
  assert_true(tfa.losses.CurveSpeedRatioLoss ==
    tfa.losses.curve_speed_ratio_loss)
end)

test("curve_acceleration_mean averages speed changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cam_y", "float32")
  local output = tfa.metrics.curve_acceleration_mean(graph, x, y,
    { length = 4, name = "curve_acceleration_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve acceleration mean")
  assert_true(tfa.metrics.CurveAccelerationMean ==
    tfa.metrics.curve_acceleration_mean)
end)

test("curve_acceleration_max returns maximum speed change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cax_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cax_y", "float32")
  local output = tfa.metrics.curve_acceleration_max(graph, x, y,
    { length = 4, name = "curve_acceleration_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve acceleration max")
  assert_true(tfa.metrics.CurveAccelerationMax ==
    tfa.metrics.curve_acceleration_max)
end)

test("curve_acceleration_min returns minimum speed change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "camin_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "camin_y", "float32")
  local output = tfa.metrics.curve_acceleration_min(graph, x, y,
    { length = 4, name = "curve_acceleration_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration min")
  assert_true(tfa.metrics.CurveAccelerationMin ==
    tfa.metrics.curve_acceleration_min)
end)

test("curve_acceleration_variance measures speed-change spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cav_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cav_y", "float32")
  local output = tfa.metrics.curve_acceleration_variance(graph, x, y,
    { length = 4, name = "curve_acceleration_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve acceleration variance")
  assert_true(tfa.metrics.CurveAccelerationVariance ==
    tfa.metrics.curve_acceleration_variance)
end)

test("curve_acceleration_std measures speed-change standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cas_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cas_y", "float32")
  local output = tfa.metrics.curve_acceleration_std(graph, x, y,
    { length = 4, name = "curve_acceleration_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve acceleration std")
  assert_true(tfa.metrics.CurveAccelerationStd ==
    tfa.metrics.curve_acceleration_std)
end)

test("curve_acceleration_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "camml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "camml_y", "float32")
  local output = tfa.losses.curve_acceleration_mean_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration mean loss")
  assert_true(tfa.losses.CurveAccelerationMeanLoss ==
    tfa.losses.curve_acceleration_mean_loss)
end)

test("curve_acceleration_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caxl_y", "float32")
  local output = tfa.losses.curve_acceleration_max_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration max loss")
  assert_true(tfa.losses.CurveAccelerationMaxLoss ==
    tfa.losses.curve_acceleration_max_loss)
end)

test("curve_acceleration_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caminl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caminl_y", "float32")
  local output = tfa.losses.curve_acceleration_min_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration min loss")
  assert_true(tfa.losses.CurveAccelerationMinLoss ==
    tfa.losses.curve_acceleration_min_loss)
end)

test("curve_acceleration_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cavl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cavl_y", "float32")
  local output = tfa.losses.curve_acceleration_variance_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration variance loss")
  assert_true(tfa.losses.CurveAccelerationVarianceLoss ==
    tfa.losses.curve_acceleration_variance_loss)
end)

test("curve_acceleration_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "casl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "casl_y", "float32")
  local output = tfa.losses.curve_acceleration_std_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration std loss")
  assert_true(tfa.losses.CurveAccelerationStdLoss ==
    tfa.losses.curve_acceleration_std_loss)
end)

test("curve_acceleration_range measures acceleration span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "carg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "carg_y", "float32")
  local output = tfa.metrics.curve_acceleration_range(graph, x, y,
    { length = 4, name = "curve_acceleration_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve acceleration range")
  assert_true(tfa.metrics.CurveAccelerationRange ==
    tfa.metrics.curve_acceleration_range)
end)

test("curve_acceleration_energy averages squared accelerations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caen_y", "float32")
  local output = tfa.metrics.curve_acceleration_energy(graph, x, y,
    { length = 4, name = "curve_acceleration_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve acceleration energy")
  assert_true(tfa.metrics.CurveAccelerationEnergy ==
    tfa.metrics.curve_acceleration_energy)
end)

test("curve_acceleration_mad measures mean absolute acceleration deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "camd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "camd_y", "float32")
  local output = tfa.metrics.curve_acceleration_mad(graph, x, y,
    { length = 4, name = "curve_acceleration_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve acceleration MAD")
  assert_true(tfa.metrics.CurveAccelerationMAD ==
    tfa.metrics.curve_acceleration_mad)
end)

test("curve_acceleration_cv measures acceleration coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cacv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cacv_y", "float32")
  local output = tfa.metrics.curve_acceleration_cv(graph, x, y,
    { length = 4, name = "curve_acceleration_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve acceleration CV")
  assert_true(tfa.metrics.CurveAccelerationCV ==
    tfa.metrics.curve_acceleration_cv)
end)

test("curve_acceleration_absolute_mean averages absolute accelerations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caam_y", "float32")
  local output = tfa.metrics.curve_acceleration_absolute_mean(graph, x, y,
    { length = 4, name = "curve_acceleration_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve acceleration absolute mean")
  assert_true(tfa.metrics.CurveAccelerationAbsoluteMean ==
    tfa.metrics.curve_acceleration_absolute_mean)
end)

test("curve_acceleration_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cargl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cargl_y", "float32")
  local output = tfa.losses.curve_acceleration_range_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration range loss")
  assert_true(tfa.losses.CurveAccelerationRangeLoss ==
    tfa.losses.curve_acceleration_range_loss)
end)

test("curve_acceleration_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caenl_y", "float32")
  local output = tfa.losses.curve_acceleration_energy_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration energy loss")
  assert_true(tfa.losses.CurveAccelerationEnergyLoss ==
    tfa.losses.curve_acceleration_energy_loss)
end)

test("curve_acceleration_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "camdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "camdl_y", "float32")
  local output = tfa.losses.curve_acceleration_mad_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration MAD loss")
  assert_true(tfa.losses.CurveAccelerationMADLoss ==
    tfa.losses.curve_acceleration_mad_loss)
end)

test("curve_acceleration_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cacvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cacvl_y", "float32")
  local output = tfa.losses.curve_acceleration_cv_loss(graph, x, y, y,
    { length = 4, name = "curve_acceleration_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration CV loss")
  assert_true(tfa.losses.CurveAccelerationCVLoss ==
    tfa.losses.curve_acceleration_cv_loss)
end)

test("curve_acceleration_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caaml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caaml_y", "float32")
  local output = tfa.losses.curve_acceleration_absolute_mean_loss(graph, x, y,
    y, { length = 4, name = "curve_acceleration_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve acceleration absolute mean loss")
  assert_true(tfa.losses.CurveAccelerationAbsoluteMeanLoss ==
    tfa.losses.curve_acceleration_absolute_mean_loss)
end)

test("curve_acceleration_l1_regularization_loss averages absolute accelerations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cal1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cal1_y", "float32")
  local output = tfa.losses.curve_acceleration_l1_regularization_loss(graph,
    x, y, { length = 4, name = "curve_acceleration_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6,
    "curve acceleration L1 regularization")
  assert_true(tfa.losses.CurveAccelerationL1RegularizationLoss ==
    tfa.losses.curve_acceleration_l1_regularization_loss)
end)

test("curve_acceleration_l2_regularization_loss averages squared accelerations", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cal2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "cal2_y", "float32")
  local output = tfa.losses.curve_acceleration_l2_regularization_loss(graph,
    x, y, { length = 4, name = "curve_acceleration_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6,
    "curve acceleration L2 regularization")
  assert_true(tfa.losses.CurveAccelerationL2RegularizationLoss ==
    tfa.losses.curve_acceleration_l2_regularization_loss)
end)

test("curve_acceleration_euclidean_regularization_loss computes norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "caeu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "caeu_y", "float32")
  local output =
    tfa.losses.curve_acceleration_euclidean_regularization_loss(graph, x, y,
      { length = 4, name = "curve_acceleration_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6,
    "curve acceleration Euclidean regularization")
  assert_true(tfa.losses.CurveAccelerationEuclideanRegularizationLoss ==
    tfa.losses.curve_acceleration_euclidean_regularization_loss)
end)

test("curve_acceleration_max_regularization_loss returns maximum absolute acceleration", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "camx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "camx_y", "float32")
  local output = tfa.losses.curve_acceleration_max_regularization_loss(graph,
    x, y, { length = 4, name = "curve_acceleration_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6,
    "curve acceleration max regularization")
  assert_true(tfa.losses.CurveAccelerationMaxRegularizationLoss ==
    tfa.losses.curve_acceleration_max_regularization_loss)
end)

test("curve_acceleration_range_regularization_loss measures acceleration range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "carg2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 4 }, "carg2_y", "float32")
  local output = tfa.losses.curve_acceleration_range_regularization_loss(
    graph, x, y, { length = 4, name = "curve_acceleration_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6,
    "curve acceleration range regularization")
  assert_true(tfa.losses.CurveAccelerationRangeRegularizationLoss ==
    tfa.losses.curve_acceleration_range_regularization_loss)
end)

test("curve_jerk_mean averages acceleration changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjm_y", "float32")
  local output = tfa.metrics.curve_jerk_mean(graph, x, y,
    { length = 5, name = "curve_jerk_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve jerk mean")
  assert_true(tfa.metrics.CurveJerkMean == tfa.metrics.curve_jerk_mean)
end)

test("curve_jerk_max returns maximum acceleration change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjx_y", "float32")
  local output = tfa.metrics.curve_jerk_max(graph, x, y,
    { length = 5, name = "curve_jerk_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve jerk max")
  assert_true(tfa.metrics.CurveJerkMax == tfa.metrics.curve_jerk_max)
end)

test("curve_jerk_min returns minimum acceleration change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjn_y", "float32")
  local output = tfa.metrics.curve_jerk_min(graph, x, y,
    { length = 5, name = "curve_jerk_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk min")
  assert_true(tfa.metrics.CurveJerkMin == tfa.metrics.curve_jerk_min)
end)

test("curve_jerk_variance measures jerk spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjv_y", "float32")
  local output = tfa.metrics.curve_jerk_variance(graph, x, y,
    { length = 5, name = "curve_jerk_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve jerk variance")
  assert_true(tfa.metrics.CurveJerkVariance ==
    tfa.metrics.curve_jerk_variance)
end)

test("curve_jerk_std measures jerk standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjs_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjs_y", "float32")
  local output = tfa.metrics.curve_jerk_std(graph, x, y,
    { length = 5, name = "curve_jerk_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve jerk std")
  assert_true(tfa.metrics.CurveJerkStd == tfa.metrics.curve_jerk_std)
end)

test("curve_jerk_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjml_y", "float32")
  local output = tfa.losses.curve_jerk_mean_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk mean loss")
  assert_true(tfa.losses.CurveJerkMeanLoss == tfa.losses.curve_jerk_mean_loss)
end)

test("curve_jerk_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjxl_y", "float32")
  local output = tfa.losses.curve_jerk_max_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk max loss")
  assert_true(tfa.losses.CurveJerkMaxLoss == tfa.losses.curve_jerk_max_loss)
end)

test("curve_jerk_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjnl_y", "float32")
  local output = tfa.losses.curve_jerk_min_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk min loss")
  assert_true(tfa.losses.CurveJerkMinLoss == tfa.losses.curve_jerk_min_loss)
end)

test("curve_jerk_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjvl_y", "float32")
  local output = tfa.losses.curve_jerk_variance_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk variance loss")
  assert_true(tfa.losses.CurveJerkVarianceLoss ==
    tfa.losses.curve_jerk_variance_loss)
end)

test("curve_jerk_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjsl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjsl_y", "float32")
  local output = tfa.losses.curve_jerk_std_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk std loss")
  assert_true(tfa.losses.CurveJerkStdLoss == tfa.losses.curve_jerk_std_loss)
end)

test("curve_jerk_range measures jerk span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjrg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjrg_y", "float32")
  local output = tfa.metrics.curve_jerk_range(graph, x, y,
    { length = 5, name = "curve_jerk_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve jerk range")
  assert_true(tfa.metrics.CurveJerkRange == tfa.metrics.curve_jerk_range)
end)

test("curve_jerk_energy averages squared jerks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjen_y", "float32")
  local output = tfa.metrics.curve_jerk_energy(graph, x, y,
    { length = 5, name = "curve_jerk_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve jerk energy")
  assert_true(tfa.metrics.CurveJerkEnergy == tfa.metrics.curve_jerk_energy)
end)

test("curve_jerk_mad measures mean absolute jerk deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjmd_y", "float32")
  local output = tfa.metrics.curve_jerk_mad(graph, x, y,
    { length = 5, name = "curve_jerk_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve jerk MAD")
  assert_true(tfa.metrics.CurveJerkMAD == tfa.metrics.curve_jerk_mad)
end)

test("curve_jerk_cv measures jerk coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjcv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjcv_y", "float32")
  local output = tfa.metrics.curve_jerk_cv(graph, x, y,
    { length = 5, name = "curve_jerk_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve jerk CV")
  assert_true(tfa.metrics.CurveJerkCV == tfa.metrics.curve_jerk_cv)
end)

test("curve_jerk_absolute_mean averages absolute jerks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjam_y", "float32")
  local output = tfa.metrics.curve_jerk_absolute_mean(graph, x, y,
    { length = 5, name = "curve_jerk_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve jerk absolute mean")
  assert_true(tfa.metrics.CurveJerkAbsoluteMean ==
    tfa.metrics.curve_jerk_absolute_mean)
end)

test("curve_jerk_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjrl_y", "float32")
  local output = tfa.losses.curve_jerk_range_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk range loss")
  assert_true(tfa.losses.CurveJerkRangeLoss ==
    tfa.losses.curve_jerk_range_loss)
end)

test("curve_jerk_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjenl_y", "float32")
  local output = tfa.losses.curve_jerk_energy_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk energy loss")
  assert_true(tfa.losses.CurveJerkEnergyLoss ==
    tfa.losses.curve_jerk_energy_loss)
end)

test("curve_jerk_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjmdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjmdl_y", "float32")
  local output = tfa.losses.curve_jerk_mad_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk MAD loss")
  assert_true(tfa.losses.CurveJerkMADLoss == tfa.losses.curve_jerk_mad_loss)
end)

test("curve_jerk_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjcvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjcvl_y", "float32")
  local output = tfa.losses.curve_jerk_cv_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk CV loss")
  assert_true(tfa.losses.CurveJerkCVLoss == tfa.losses.curve_jerk_cv_loss)
end)

test("curve_jerk_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjam_y", "float32")
  local output = tfa.losses.curve_jerk_absolute_mean_loss(graph, x, y, y,
    { length = 5, name = "curve_jerk_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve jerk absolute mean loss")
  assert_true(tfa.losses.CurveJerkAbsoluteMeanLoss ==
    tfa.losses.curve_jerk_absolute_mean_loss)
end)

test("curve_jerk_l1_regularization_loss averages absolute jerks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjl1_y", "float32")
  local output = tfa.losses.curve_jerk_l1_regularization_loss(graph, x, y,
    { length = 5, name = "curve_jerk_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve jerk L1 regularization")
  assert_true(tfa.losses.CurveJerkL1RegularizationLoss ==
    tfa.losses.curve_jerk_l1_regularization_loss)
end)

test("curve_jerk_l2_regularization_loss averages squared jerks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjl2_y", "float32")
  local output = tfa.losses.curve_jerk_l2_regularization_loss(graph, x, y,
    { length = 5, name = "curve_jerk_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve jerk L2 regularization")
  assert_true(tfa.losses.CurveJerkL2RegularizationLoss ==
    tfa.losses.curve_jerk_l2_regularization_loss)
end)

test("curve_jerk_euclidean_regularization_loss computes jerk norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjeu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjeu_y", "float32")
  local output = tfa.losses.curve_jerk_euclidean_regularization_loss(graph, x,
    y, { length = 5, name = "curve_jerk_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve jerk Euclidean regularization")
  assert_true(tfa.losses.CurveJerkEuclideanRegularizationLoss ==
    tfa.losses.curve_jerk_euclidean_regularization_loss)
end)

test("curve_jerk_max_regularization_loss returns maximum absolute jerk", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjmx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjmx_y", "float32")
  local output = tfa.losses.curve_jerk_max_regularization_loss(graph, x, y,
    { length = 5, name = "curve_jerk_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve jerk max regularization")
  assert_true(tfa.losses.CurveJerkMaxRegularizationLoss ==
    tfa.losses.curve_jerk_max_regularization_loss)
end)

test("curve_jerk_range_regularization_loss measures jerk range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 5 }, "cjrg2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 7 }, "cjrg2_y", "float32")
  local output = tfa.losses.curve_jerk_range_regularization_loss(graph, x, y,
    { length = 5, name = "curve_jerk_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve jerk range regularization")
  assert_true(tfa.losses.CurveJerkRangeRegularizationLoss ==
    tfa.losses.curve_jerk_range_regularization_loss)
end)

test("curve_snap_mean averages jerk changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csm_y", "float32")
  local output = tfa.metrics.curve_snap_mean(graph, x, y,
    { length = 6, name = "curve_snap_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve snap mean")
  assert_true(tfa.metrics.CurveSnapMean == tfa.metrics.curve_snap_mean)
end)

test("curve_snap_max returns maximum jerk change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csx_y", "float32")
  local output = tfa.metrics.curve_snap_max(graph, x, y,
    { length = 6, name = "curve_snap_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve snap max")
  assert_true(tfa.metrics.CurveSnapMax == tfa.metrics.curve_snap_max)
end)

test("curve_snap_min returns minimum jerk change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csn_y", "float32")
  local output = tfa.metrics.curve_snap_min(graph, x, y,
    { length = 6, name = "curve_snap_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap min")
  assert_true(tfa.metrics.CurveSnapMin == tfa.metrics.curve_snap_min)
end)

test("curve_snap_variance measures snap spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csv_y", "float32")
  local output = tfa.metrics.curve_snap_variance(graph, x, y,
    { length = 6, name = "curve_snap_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve snap variance")
  assert_true(tfa.metrics.CurveSnapVariance ==
    tfa.metrics.curve_snap_variance)
end)

test("curve_snap_std measures snap standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "css_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "css_y", "float32")
  local output = tfa.metrics.curve_snap_std(graph, x, y,
    { length = 6, name = "curve_snap_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve snap std")
  assert_true(tfa.metrics.CurveSnapStd == tfa.metrics.curve_snap_std)
end)

test("curve_snap_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csml_y", "float32")
  local output = tfa.losses.curve_snap_mean_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap mean loss")
  assert_true(tfa.losses.CurveSnapMeanLoss == tfa.losses.curve_snap_mean_loss)
end)

test("curve_snap_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csxl_y", "float32")
  local output = tfa.losses.curve_snap_max_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap max loss")
  assert_true(tfa.losses.CurveSnapMaxLoss == tfa.losses.curve_snap_max_loss)
end)

test("curve_snap_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csnl_y", "float32")
  local output = tfa.losses.curve_snap_min_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap min loss")
  assert_true(tfa.losses.CurveSnapMinLoss == tfa.losses.curve_snap_min_loss)
end)

test("curve_snap_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csvl_y", "float32")
  local output = tfa.losses.curve_snap_variance_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap variance loss")
  assert_true(tfa.losses.CurveSnapVarianceLoss ==
    tfa.losses.curve_snap_variance_loss)
end)

test("curve_snap_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "cssl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "cssl_y", "float32")
  local output = tfa.losses.curve_snap_std_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap std loss")
  assert_true(tfa.losses.CurveSnapStdLoss == tfa.losses.curve_snap_std_loss)
end)

test("curve_snap_range measures snap span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csrng_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csrng_y", "float32")
  local output = tfa.metrics.curve_snap_range(graph, x, y,
    { length = 6, name = "curve_snap_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve snap range")
  assert_true(tfa.metrics.CurveSnapRange == tfa.metrics.curve_snap_range)
end)

test("curve_snap_energy averages squared snaps", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csen2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csen2_y", "float32")
  local output = tfa.metrics.curve_snap_energy(graph, x, y,
    { length = 6, name = "curve_snap_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve snap energy")
  assert_true(tfa.metrics.CurveSnapEnergy == tfa.metrics.curve_snap_energy)
end)

test("curve_snap_mad measures mean absolute snap deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csmd_y", "float32")
  local output = tfa.metrics.curve_snap_mad(graph, x, y,
    { length = 6, name = "curve_snap_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve snap MAD")
  assert_true(tfa.metrics.CurveSnapMAD == tfa.metrics.curve_snap_mad)
end)

test("curve_snap_cv measures snap coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "cscv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "cscv_y", "float32")
  local output = tfa.metrics.curve_snap_cv(graph, x, y,
    { length = 6, name = "curve_snap_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve snap CV")
  assert_true(tfa.metrics.CurveSnapCV == tfa.metrics.curve_snap_cv)
end)

test("curve_snap_absolute_mean averages absolute snaps", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csam2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csam2_y", "float32")
  local output = tfa.metrics.curve_snap_absolute_mean(graph, x, y,
    { length = 6, name = "curve_snap_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve snap absolute mean")
  assert_true(tfa.metrics.CurveSnapAbsoluteMean ==
    tfa.metrics.curve_snap_absolute_mean)
end)

test("curve_snap_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csrl_y", "float32")
  local output = tfa.losses.curve_snap_range_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap range loss")
  assert_true(tfa.losses.CurveSnapRangeLoss ==
    tfa.losses.curve_snap_range_loss)
end)

test("curve_snap_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csenl_y", "float32")
  local output = tfa.losses.curve_snap_energy_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap energy loss")
  assert_true(tfa.losses.CurveSnapEnergyLoss ==
    tfa.losses.curve_snap_energy_loss)
end)

test("curve_snap_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csmdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csmdl_y", "float32")
  local output = tfa.losses.curve_snap_mad_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap MAD loss")
  assert_true(tfa.losses.CurveSnapMADLoss == tfa.losses.curve_snap_mad_loss)
end)

test("curve_snap_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "cscvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "cscvl_y", "float32")
  local output = tfa.losses.curve_snap_cv_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap CV loss")
  assert_true(tfa.losses.CurveSnapCVLoss == tfa.losses.curve_snap_cv_loss)
end)

test("curve_snap_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csaml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csaml_y", "float32")
  local output = tfa.losses.curve_snap_absolute_mean_loss(graph, x, y, y,
    { length = 6, name = "curve_snap_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve snap absolute mean loss")
  assert_true(tfa.losses.CurveSnapAbsoluteMeanLoss ==
    tfa.losses.curve_snap_absolute_mean_loss)
end)

test("curve_snap_l1_regularization_loss averages absolute snaps", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csl1_y", "float32")
  local output = tfa.losses.curve_snap_l1_regularization_loss(graph, x, y,
    { length = 6, name = "curve_snap_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve snap L1 regularization")
  assert_true(tfa.losses.CurveSnapL1RegularizationLoss ==
    tfa.losses.curve_snap_l1_regularization_loss)
end)

test("curve_snap_l2_regularization_loss averages squared snaps", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csl2_y", "float32")
  local output = tfa.losses.curve_snap_l2_regularization_loss(graph, x, y,
    { length = 6, name = "curve_snap_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve snap L2 regularization")
  assert_true(tfa.losses.CurveSnapL2RegularizationLoss ==
    tfa.losses.curve_snap_l2_regularization_loss)
end)

test("curve_snap_euclidean_regularization_loss computes snap norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "cseu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "cseu_y", "float32")
  local output = tfa.losses.curve_snap_euclidean_regularization_loss(graph, x,
    y, { length = 6, name = "curve_snap_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve snap Euclidean regularization")
  assert_true(tfa.losses.CurveSnapEuclideanRegularizationLoss ==
    tfa.losses.curve_snap_euclidean_regularization_loss)
end)

test("curve_snap_max_regularization_loss returns maximum absolute snap", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csmx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csmx_y", "float32")
  local output = tfa.losses.curve_snap_max_regularization_loss(graph, x, y,
    { length = 6, name = "curve_snap_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve snap max regularization")
  assert_true(tfa.losses.CurveSnapMaxRegularizationLoss ==
    tfa.losses.curve_snap_max_regularization_loss)
end)

test("curve_snap_range_regularization_loss measures snap range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 6 }, "csrng2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 8 }, "csrng2_y", "float32")
  local output = tfa.losses.curve_snap_range_regularization_loss(graph, x, y,
    { length = 6, name = "curve_snap_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve snap range regularization")
  assert_true(tfa.losses.CurveSnapRangeRegularizationLoss ==
    tfa.losses.curve_snap_range_regularization_loss)
end)

test("curve_crackle_mean averages snap changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccm_y", "float32")
  local output = tfa.metrics.curve_crackle_mean(graph, x, y,
    { length = 7, name = "curve_crackle_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve crackle mean")
  assert_true(tfa.metrics.CurveCrackleMean == tfa.metrics.curve_crackle_mean)
end)

test("curve_crackle_max returns maximum snap change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccx_y", "float32")
  local output = tfa.metrics.curve_crackle_max(graph, x, y,
    { length = 7, name = "curve_crackle_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve crackle max")
  assert_true(tfa.metrics.CurveCrackleMax == tfa.metrics.curve_crackle_max)
end)

test("curve_crackle_min returns minimum snap change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccn_y", "float32")
  local output = tfa.metrics.curve_crackle_min(graph, x, y,
    { length = 7, name = "curve_crackle_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle min")
  assert_true(tfa.metrics.CurveCrackleMin == tfa.metrics.curve_crackle_min)
end)

test("curve_crackle_variance measures crackle spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccv_y", "float32")
  local output = tfa.metrics.curve_crackle_variance(graph, x, y,
    { length = 7, name = "curve_crackle_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve crackle variance")
  assert_true(tfa.metrics.CurveCrackleVariance ==
    tfa.metrics.curve_crackle_variance)
end)

test("curve_crackle_std measures crackle standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccs_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccs_y", "float32")
  local output = tfa.metrics.curve_crackle_std(graph, x, y,
    { length = 7, name = "curve_crackle_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve crackle std")
  assert_true(tfa.metrics.CurveCrackleStd == tfa.metrics.curve_crackle_std)
end)

test("curve_crackle_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccml2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccml2_y", "float32")
  local output = tfa.losses.curve_crackle_mean_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle mean loss")
  assert_true(tfa.losses.CurveCrackleMeanLoss ==
    tfa.losses.curve_crackle_mean_loss)
end)

test("curve_crackle_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccxl_y", "float32")
  local output = tfa.losses.curve_crackle_max_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle max loss")
  assert_true(tfa.losses.CurveCrackleMaxLoss ==
    tfa.losses.curve_crackle_max_loss)
end)

test("curve_crackle_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccnl_y", "float32")
  local output = tfa.losses.curve_crackle_min_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle min loss")
  assert_true(tfa.losses.CurveCrackleMinLoss ==
    tfa.losses.curve_crackle_min_loss)
end)

test("curve_crackle_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccvl_y", "float32")
  local output = tfa.losses.curve_crackle_variance_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle variance loss")
  assert_true(tfa.losses.CurveCrackleVarianceLoss ==
    tfa.losses.curve_crackle_variance_loss)
end)

test("curve_crackle_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccsl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccsl_y", "float32")
  local output = tfa.losses.curve_crackle_std_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle std loss")
  assert_true(tfa.losses.CurveCrackleStdLoss ==
    tfa.losses.curve_crackle_std_loss)
end)

test("curve_crackle_range measures crackle span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccrg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccrg_y", "float32")
  local output = tfa.metrics.curve_crackle_range(graph, x, y,
    { length = 7, name = "curve_crackle_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve crackle range")
  assert_true(tfa.metrics.CurveCrackleRange ==
    tfa.metrics.curve_crackle_range)
end)

test("curve_crackle_energy averages squared crackles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccen_y", "float32")
  local output = tfa.metrics.curve_crackle_energy(graph, x, y,
    { length = 7, name = "curve_crackle_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve crackle energy")
  assert_true(tfa.metrics.CurveCrackleEnergy ==
    tfa.metrics.curve_crackle_energy)
end)

test("curve_crackle_mad measures mean absolute crackle deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccmd_y", "float32")
  local output = tfa.metrics.curve_crackle_mad(graph, x, y,
    { length = 7, name = "curve_crackle_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve crackle MAD")
  assert_true(tfa.metrics.CurveCrackleMAD == tfa.metrics.curve_crackle_mad)
end)

test("curve_crackle_cv measures crackle coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "cccv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "cccv_y", "float32")
  local output = tfa.metrics.curve_crackle_cv(graph, x, y,
    { length = 7, name = "curve_crackle_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve crackle CV")
  assert_true(tfa.metrics.CurveCrackleCV == tfa.metrics.curve_crackle_cv)
end)

test("curve_crackle_absolute_mean averages absolute crackles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccam_y", "float32")
  local output = tfa.metrics.curve_crackle_absolute_mean(graph, x, y,
    { length = 7, name = "curve_crackle_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve crackle absolute mean")
  assert_true(tfa.metrics.CurveCrackleAbsoluteMean ==
    tfa.metrics.curve_crackle_absolute_mean)
end)

test("curve_crackle_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccrl_y", "float32")
  local output = tfa.losses.curve_crackle_range_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle range loss")
  assert_true(tfa.losses.CurveCrackleRangeLoss ==
    tfa.losses.curve_crackle_range_loss)
end)

test("curve_crackle_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccenl_y", "float32")
  local output = tfa.losses.curve_crackle_energy_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle energy loss")
  assert_true(tfa.losses.CurveCrackleEnergyLoss ==
    tfa.losses.curve_crackle_energy_loss)
end)

test("curve_crackle_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccmdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccmdl_y", "float32")
  local output = tfa.losses.curve_crackle_mad_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle MAD loss")
  assert_true(tfa.losses.CurveCrackleMADLoss ==
    tfa.losses.curve_crackle_mad_loss)
end)

test("curve_crackle_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "cccvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "cccvl_y", "float32")
  local output = tfa.losses.curve_crackle_cv_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle CV loss")
  assert_true(tfa.losses.CurveCrackleCVLoss ==
    tfa.losses.curve_crackle_cv_loss)
end)

test("curve_crackle_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccaml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccaml_y", "float32")
  local output = tfa.losses.curve_crackle_absolute_mean_loss(graph, x, y, y,
    { length = 7, name = "curve_crackle_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve crackle absolute mean loss")
  assert_true(tfa.losses.CurveCrackleAbsoluteMeanLoss ==
    tfa.losses.curve_crackle_absolute_mean_loss)
end)

test("curve_crackle_l1_regularization_loss averages absolute crackles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccl1_y", "float32")
  local output = tfa.losses.curve_crackle_l1_regularization_loss(graph, x, y,
    { length = 7, name = "curve_crackle_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve crackle L1 regularization")
  assert_true(tfa.losses.CurveCrackleL1RegularizationLoss ==
    tfa.losses.curve_crackle_l1_regularization_loss)
end)

test("curve_crackle_l2_regularization_loss averages squared crackles", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccl2_y", "float32")
  local output = tfa.losses.curve_crackle_l2_regularization_loss(graph, x, y,
    { length = 7, name = "curve_crackle_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve crackle L2 regularization")
  assert_true(tfa.losses.CurveCrackleL2RegularizationLoss ==
    tfa.losses.curve_crackle_l2_regularization_loss)
end)

test("curve_crackle_euclidean_regularization_loss computes crackle norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "cceu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "cceu_y", "float32")
  local output = tfa.losses.curve_crackle_euclidean_regularization_loss(
    graph, x, y, { length = 7, name = "curve_crackle_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve crackle Euclidean regularization")
  assert_true(tfa.losses.CurveCrackleEuclideanRegularizationLoss ==
    tfa.losses.curve_crackle_euclidean_regularization_loss)
end)

test("curve_crackle_max_regularization_loss returns maximum absolute crackle", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccmx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccmx_y", "float32")
  local output = tfa.losses.curve_crackle_max_regularization_loss(graph, x, y,
    { length = 7, name = "curve_crackle_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve crackle max regularization")
  assert_true(tfa.losses.CurveCrackleMaxRegularizationLoss ==
    tfa.losses.curve_crackle_max_regularization_loss)
end)

test("curve_crackle_range_regularization_loss measures crackle range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 7 }, "ccrg3_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 9 }, "ccrg3_y", "float32")
  local output = tfa.losses.curve_crackle_range_regularization_loss(graph, x,
    y, { length = 7, name = "curve_crackle_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve crackle range regularization")
  assert_true(tfa.losses.CurveCrackleRangeRegularizationLoss ==
    tfa.losses.curve_crackle_range_regularization_loss)
end)

test("curve_pop_mean averages crackle changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpm_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpm_y", "float32")
  local output = tfa.metrics.curve_pop_mean(graph, x, y,
    { length = 8, name = "curve_pop_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve pop mean")
  assert_true(tfa.metrics.CurvePopMean == tfa.metrics.curve_pop_mean)
end)

test("curve_pop_max returns maximum crackle change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpx_y", "float32")
  local output = tfa.metrics.curve_pop_max(graph, x, y,
    { length = 8, name = "curve_pop_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve pop max")
  assert_true(tfa.metrics.CurvePopMax == tfa.metrics.curve_pop_max)
end)

test("curve_pop_min returns minimum crackle change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpn_y", "float32")
  local output = tfa.metrics.curve_pop_min(graph, x, y,
    { length = 8, name = "curve_pop_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop min")
  assert_true(tfa.metrics.CurvePopMin == tfa.metrics.curve_pop_min)
end)

test("curve_pop_variance measures pop spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpv_y", "float32")
  local output = tfa.metrics.curve_pop_variance(graph, x, y,
    { length = 8, name = "curve_pop_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve pop variance")
  assert_true(tfa.metrics.CurvePopVariance == tfa.metrics.curve_pop_variance)
end)

test("curve_pop_std measures pop standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cps_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cps_y", "float32")
  local output = tfa.metrics.curve_pop_std(graph, x, y,
    { length = 8, name = "curve_pop_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve pop std")
  assert_true(tfa.metrics.CurvePopStd == tfa.metrics.curve_pop_std)
end)

test("curve_pop_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpml_y", "float32")
  local output = tfa.losses.curve_pop_mean_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop mean loss")
  assert_true(tfa.losses.CurvePopMeanLoss == tfa.losses.curve_pop_mean_loss)
end)

test("curve_pop_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpxl_y", "float32")
  local output = tfa.losses.curve_pop_max_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop max loss")
  assert_true(tfa.losses.CurvePopMaxLoss == tfa.losses.curve_pop_max_loss)
end)

test("curve_pop_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpnl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpnl_y", "float32")
  local output = tfa.losses.curve_pop_min_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop min loss")
  assert_true(tfa.losses.CurvePopMinLoss == tfa.losses.curve_pop_min_loss)
end)

test("curve_pop_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpvl_y", "float32")
  local output = tfa.losses.curve_pop_variance_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop variance loss")
  assert_true(tfa.losses.CurvePopVarianceLoss ==
    tfa.losses.curve_pop_variance_loss)
end)

test("curve_pop_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpsl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpsl_y", "float32")
  local output = tfa.losses.curve_pop_std_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop std loss")
  assert_true(tfa.losses.CurvePopStdLoss == tfa.losses.curve_pop_std_loss)
end)

test("curve_pop_range measures pop span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cprg_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cprg_y", "float32")
  local output = tfa.metrics.curve_pop_range(graph, x, y,
    { length = 8, name = "curve_pop_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve pop range")
  assert_true(tfa.metrics.CurvePopRange == tfa.metrics.curve_pop_range)
end)

test("curve_pop_energy averages squared pops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpen_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpen_y", "float32")
  local output = tfa.metrics.curve_pop_energy(graph, x, y,
    { length = 8, name = "curve_pop_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve pop energy")
  assert_true(tfa.metrics.CurvePopEnergy == tfa.metrics.curve_pop_energy)
end)

test("curve_pop_mad measures mean absolute pop deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpmd_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpmd_y", "float32")
  local output = tfa.metrics.curve_pop_mad(graph, x, y,
    { length = 8, name = "curve_pop_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve pop MAD")
  assert_true(tfa.metrics.CurvePopMAD == tfa.metrics.curve_pop_mad)
end)

test("curve_pop_cv measures pop coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpcv_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpcv_y", "float32")
  local output = tfa.metrics.curve_pop_cv(graph, x, y,
    { length = 8, name = "curve_pop_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve pop CV")
  assert_true(tfa.metrics.CurvePopCV == tfa.metrics.curve_pop_cv)
end)

test("curve_pop_absolute_mean averages absolute pops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpam_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpam_y", "float32")
  local output = tfa.metrics.curve_pop_absolute_mean(graph, x, y,
    { length = 8, name = "curve_pop_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve pop absolute mean")
  assert_true(tfa.metrics.CurvePopAbsoluteMean ==
    tfa.metrics.curve_pop_absolute_mean)
end)

test("curve_pop_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cprgl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cprgl_y", "float32")
  local output = tfa.losses.curve_pop_range_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop range loss")
  assert_true(tfa.losses.CurvePopRangeLoss == tfa.losses.curve_pop_range_loss)
end)

test("curve_pop_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpenl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpenl_y", "float32")
  local output = tfa.losses.curve_pop_energy_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop energy loss")
  assert_true(tfa.losses.CurvePopEnergyLoss == tfa.losses.curve_pop_energy_loss)
end)

test("curve_pop_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpmdl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpmdl_y", "float32")
  local output = tfa.losses.curve_pop_mad_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop MAD loss")
  assert_true(tfa.losses.CurvePopMADLoss == tfa.losses.curve_pop_mad_loss)
end)

test("curve_pop_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpcvl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpcvl_y", "float32")
  local output = tfa.losses.curve_pop_cv_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop CV loss")
  assert_true(tfa.losses.CurvePopCVLoss == tfa.losses.curve_pop_cv_loss)
end)

test("curve_pop_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpaml_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpaml_y", "float32")
  local output = tfa.losses.curve_pop_absolute_mean_loss(graph, x, y, y,
    { length = 8, name = "curve_pop_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve pop absolute mean loss")
  assert_true(tfa.losses.CurvePopAbsoluteMeanLoss ==
    tfa.losses.curve_pop_absolute_mean_loss)
end)

test("curve_pop_l1_regularization_loss averages absolute pops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpl1_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpl1_y", "float32")
  local output = tfa.losses.curve_pop_l1_regularization_loss(graph, x, y,
    { length = 8, name = "curve_pop_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve pop L1 regularization")
  assert_true(tfa.losses.CurvePopL1RegularizationLoss ==
    tfa.losses.curve_pop_l1_regularization_loss)
end)

test("curve_pop_l2_regularization_loss averages squared pops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpl2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpl2_y", "float32")
  local output = tfa.losses.curve_pop_l2_regularization_loss(graph, x, y,
    { length = 8, name = "curve_pop_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve pop L2 regularization")
  assert_true(tfa.losses.CurvePopL2RegularizationLoss ==
    tfa.losses.curve_pop_l2_regularization_loss)
end)

test("curve_pop_euclidean_regularization_loss computes pop norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpeu_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpeu_y", "float32")
  local output = tfa.losses.curve_pop_euclidean_regularization_loss(graph, x,
    y, { length = 8, name = "curve_pop_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve pop Euclidean regularization")
  assert_true(tfa.losses.CurvePopEuclideanRegularizationLoss ==
    tfa.losses.curve_pop_euclidean_regularization_loss)
end)

test("curve_pop_max_regularization_loss returns maximum absolute pop", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cpmx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cpmx_y", "float32")
  local output = tfa.losses.curve_pop_max_regularization_loss(graph, x, y,
    { length = 8, name = "curve_pop_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve pop max regularization")
  assert_true(tfa.losses.CurvePopMaxRegularizationLoss ==
    tfa.losses.curve_pop_max_regularization_loss)
end)

test("curve_pop_range_regularization_loss measures pop range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 8 }, "cprg4_x", "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 10 }, "cprg4_y", "float32")
  local output = tfa.losses.curve_pop_range_regularization_loss(graph, x, y,
    { length = 8, name = "curve_pop_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve pop range regularization")
  assert_true(tfa.losses.CurvePopRangeRegularizationLoss ==
    tfa.losses.curve_pop_range_regularization_loss)
end)

test("curve_drop_mean averages pop changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdm_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdm_y",
    "float32")
  local output = tfa.metrics.curve_drop_mean(graph, x, y,
    { length = 9, name = "curve_drop_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve drop mean")
  assert_true(tfa.metrics.CurveDropMean == tfa.metrics.curve_drop_mean)
end)

test("curve_drop_max returns maximum pop change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdx_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdx_y",
    "float32")
  local output = tfa.metrics.curve_drop_max(graph, x, y,
    { length = 9, name = "curve_drop_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve drop max")
  assert_true(tfa.metrics.CurveDropMax == tfa.metrics.curve_drop_max)
end)

test("curve_drop_min returns minimum pop change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdn_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdn_y",
    "float32")
  local output = tfa.metrics.curve_drop_min(graph, x, y,
    { length = 9, name = "curve_drop_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop min")
  assert_true(tfa.metrics.CurveDropMin == tfa.metrics.curve_drop_min)
end)

test("curve_drop_variance measures drop spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdv_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdv_y",
    "float32")
  local output = tfa.metrics.curve_drop_variance(graph, x, y,
    { length = 9, name = "curve_drop_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve drop variance")
  assert_true(tfa.metrics.CurveDropVariance == tfa.metrics.curve_drop_variance)
end)

test("curve_drop_std measures drop standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cds_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cds_y",
    "float32")
  local output = tfa.metrics.curve_drop_std(graph, x, y,
    { length = 9, name = "curve_drop_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve drop std")
  assert_true(tfa.metrics.CurveDropStd == tfa.metrics.curve_drop_std)
end)

test("curve_drop_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdml_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdml_y",
    "float32")
  local output = tfa.losses.curve_drop_mean_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop mean loss")
  assert_true(tfa.losses.CurveDropMeanLoss == tfa.losses.curve_drop_mean_loss)
end)

test("curve_drop_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdxl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdxl_y",
    "float32")
  local output = tfa.losses.curve_drop_max_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop max loss")
  assert_true(tfa.losses.CurveDropMaxLoss == tfa.losses.curve_drop_max_loss)
end)

test("curve_drop_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdnl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdnl_y",
    "float32")
  local output = tfa.losses.curve_drop_min_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop min loss")
  assert_true(tfa.losses.CurveDropMinLoss == tfa.losses.curve_drop_min_loss)
end)

test("curve_drop_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdvl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdvl_y",
    "float32")
  local output = tfa.losses.curve_drop_variance_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop variance loss")
  assert_true(tfa.losses.CurveDropVarianceLoss ==
    tfa.losses.curve_drop_variance_loss)
end)

test("curve_drop_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdsl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdsl_y",
    "float32")
  local output = tfa.losses.curve_drop_std_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop std loss")
  assert_true(tfa.losses.CurveDropStdLoss == tfa.losses.curve_drop_std_loss)
end)

test("curve_drop_range measures drop span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdrg_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdrg_y",
    "float32")
  local output = tfa.metrics.curve_drop_range(graph, x, y,
    { length = 9, name = "curve_drop_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve drop range")
  assert_true(tfa.metrics.CurveDropRange == tfa.metrics.curve_drop_range)
end)

test("curve_drop_energy averages squared drops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cden_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cden_y",
    "float32")
  local output = tfa.metrics.curve_drop_energy(graph, x, y,
    { length = 9, name = "curve_drop_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve drop energy")
  assert_true(tfa.metrics.CurveDropEnergy == tfa.metrics.curve_drop_energy)
end)

test("curve_drop_mad measures mean absolute drop deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdmd_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdmd_y",
    "float32")
  local output = tfa.metrics.curve_drop_mad(graph, x, y,
    { length = 9, name = "curve_drop_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve drop MAD")
  assert_true(tfa.metrics.CurveDropMAD == tfa.metrics.curve_drop_mad)
end)

test("curve_drop_cv measures drop coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdcv_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdcv_y",
    "float32")
  local output = tfa.metrics.curve_drop_cv(graph, x, y,
    { length = 9, name = "curve_drop_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve drop CV")
  assert_true(tfa.metrics.CurveDropCV == tfa.metrics.curve_drop_cv)
end)

test("curve_drop_absolute_mean averages absolute drops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdam_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdam_y",
    "float32")
  local output = tfa.metrics.curve_drop_absolute_mean(graph, x, y,
    { length = 9, name = "curve_drop_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve drop absolute mean")
  assert_true(tfa.metrics.CurveDropAbsoluteMean ==
    tfa.metrics.curve_drop_absolute_mean)
end)

test("curve_drop_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdrl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdrl_y",
    "float32")
  local output = tfa.losses.curve_drop_range_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop range loss")
  assert_true(tfa.losses.CurveDropRangeLoss == tfa.losses.curve_drop_range_loss)
end)

test("curve_drop_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdenl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdenl_y",
    "float32")
  local output = tfa.losses.curve_drop_energy_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop energy loss")
  assert_true(tfa.losses.CurveDropEnergyLoss ==
    tfa.losses.curve_drop_energy_loss)
end)

test("curve_drop_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdmdl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdmdl_y",
    "float32")
  local output = tfa.losses.curve_drop_mad_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop MAD loss")
  assert_true(tfa.losses.CurveDropMADLoss == tfa.losses.curve_drop_mad_loss)
end)

test("curve_drop_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdcvl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdcvl_y",
    "float32")
  local output = tfa.losses.curve_drop_cv_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop CV loss")
  assert_true(tfa.losses.CurveDropCVLoss == tfa.losses.curve_drop_cv_loss)
end)

test("curve_drop_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdaml_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdaml_y",
    "float32")
  local output = tfa.losses.curve_drop_absolute_mean_loss(graph, x, y, y,
    { length = 9, name = "curve_drop_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve drop absolute mean loss")
  assert_true(tfa.losses.CurveDropAbsoluteMeanLoss ==
    tfa.losses.curve_drop_absolute_mean_loss)
end)

test("curve_drop_l1_regularization_loss averages absolute drops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdl1_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdl1_y",
    "float32")
  local output = tfa.losses.curve_drop_l1_regularization_loss(graph, x, y,
    { length = 9, name = "curve_drop_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve drop L1 regularization")
  assert_true(tfa.losses.CurveDropL1RegularizationLoss ==
    tfa.losses.curve_drop_l1_regularization_loss)
end)

test("curve_drop_l2_regularization_loss averages squared drops", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdl2_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdl2_y",
    "float32")
  local output = tfa.losses.curve_drop_l2_regularization_loss(graph, x, y,
    { length = 9, name = "curve_drop_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve drop L2 regularization")
  assert_true(tfa.losses.CurveDropL2RegularizationLoss ==
    tfa.losses.curve_drop_l2_regularization_loss)
end)

test("curve_drop_euclidean_regularization_loss computes drop norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdeu_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdeu_y",
    "float32")
  local output = tfa.losses.curve_drop_euclidean_regularization_loss(graph, x,
    y, { length = 9, name = "curve_drop_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve drop Euclidean regularization")
  assert_true(tfa.losses.CurveDropEuclideanRegularizationLoss ==
    tfa.losses.curve_drop_euclidean_regularization_loss)
end)

test("curve_drop_max_regularization_loss returns maximum absolute drop", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdmx_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdmx_y",
    "float32")
  local output = tfa.losses.curve_drop_max_regularization_loss(graph, x, y,
    { length = 9, name = "curve_drop_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve drop max regularization")
  assert_true(tfa.losses.CurveDropMaxRegularizationLoss ==
    tfa.losses.curve_drop_max_regularization_loss)
end)

test("curve_drop_range_regularization_loss measures drop range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 9 }, "cdrg5_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 11 }, "cdrg5_y",
    "float32")
  local output = tfa.losses.curve_drop_range_regularization_loss(graph, x, y,
    { length = 9, name = "curve_drop_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve drop range regularization")
  assert_true(tfa.losses.CurveDropRangeRegularizationLoss ==
    tfa.losses.curve_drop_range_regularization_loss)
end)

test("curve_lock_mean averages drop changes", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clm_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clm_y",
    "float32")
  local output = tfa.metrics.curve_lock_mean(graph, x, y,
    { length = 10, name = "curve_lock_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve lock mean")
  assert_true(tfa.metrics.CurveLockMean == tfa.metrics.curve_lock_mean)
end)

test("curve_lock_max returns maximum drop change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clx_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clx_y",
    "float32")
  local output = tfa.metrics.curve_lock_max(graph, x, y,
    { length = 10, name = "curve_lock_max" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve lock max")
  assert_true(tfa.metrics.CurveLockMax == tfa.metrics.curve_lock_max)
end)

test("curve_lock_min returns minimum drop change", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "cln_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "cln_y",
    "float32")
  local output = tfa.metrics.curve_lock_min(graph, x, y,
    { length = 10, name = "curve_lock_min" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock min")
  assert_true(tfa.metrics.CurveLockMin == tfa.metrics.curve_lock_min)
end)

test("curve_lock_variance measures lock spread", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clv_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clv_y",
    "float32")
  local output = tfa.metrics.curve_lock_variance(graph, x, y,
    { length = 10, name = "curve_lock_variance" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 4, 1e-6, "curve lock variance")
  assert_true(tfa.metrics.CurveLockVariance == tfa.metrics.curve_lock_variance)
end)

test("curve_lock_std measures lock standard deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "cls_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "cls_y",
    "float32")
  local output = tfa.metrics.curve_lock_std(graph, x, y,
    { length = 10, name = "curve_lock_std" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve lock std")
  assert_true(tfa.metrics.CurveLockStd == tfa.metrics.curve_lock_std)
end)

test("curve_lock_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clml_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clml_y",
    "float32")
  local output = tfa.losses.curve_lock_mean_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock mean loss")
  assert_true(tfa.losses.CurveLockMeanLoss == tfa.losses.curve_lock_mean_loss)
end)

test("curve_lock_max_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clxl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clxl_y",
    "float32")
  local output = tfa.losses.curve_lock_max_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_max_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock max loss")
  assert_true(tfa.losses.CurveLockMaxLoss == tfa.losses.curve_lock_max_loss)
end)

test("curve_lock_min_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clnl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clnl_y",
    "float32")
  local output = tfa.losses.curve_lock_min_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_min_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock min loss")
  assert_true(tfa.losses.CurveLockMinLoss == tfa.losses.curve_lock_min_loss)
end)

test("curve_lock_variance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clvl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clvl_y",
    "float32")
  local output = tfa.losses.curve_lock_variance_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_variance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock variance loss")
  assert_true(tfa.losses.CurveLockVarianceLoss ==
    tfa.losses.curve_lock_variance_loss)
end)

test("curve_lock_std_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clsl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clsl_y",
    "float32")
  local output = tfa.losses.curve_lock_std_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_std_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock std loss")
  assert_true(tfa.losses.CurveLockStdLoss == tfa.losses.curve_lock_std_loss)
end)

test("curve_lock_range measures lock span", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clrg_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clrg_y",
    "float32")
  local output = tfa.metrics.curve_lock_range(graph, x, y,
    { length = 10, name = "curve_lock_range" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve lock range")
  assert_true(tfa.metrics.CurveLockRange == tfa.metrics.curve_lock_range)
end)

test("curve_lock_energy averages squared locks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clen_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clen_y",
    "float32")
  local output = tfa.metrics.curve_lock_energy(graph, x, y,
    { length = 10, name = "curve_lock_energy" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve lock energy")
  assert_true(tfa.metrics.CurveLockEnergy == tfa.metrics.curve_lock_energy)
end)

test("curve_lock_mad measures mean absolute lock deviation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clmd_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clmd_y",
    "float32")
  local output = tfa.metrics.curve_lock_mad(graph, x, y,
    { length = 10, name = "curve_lock_mad" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve lock MAD")
  assert_true(tfa.metrics.CurveLockMAD == tfa.metrics.curve_lock_mad)
end)

test("curve_lock_cv measures lock coefficient of variation", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clcv_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clcv_y",
    "float32")
  local output = tfa.metrics.curve_lock_cv(graph, x, y,
    { length = 10, name = "curve_lock_cv" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve lock CV")
  assert_true(tfa.metrics.CurveLockCV == tfa.metrics.curve_lock_cv)
end)

test("curve_lock_absolute_mean averages absolute locks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clam_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clam_y",
    "float32")
  local output = tfa.metrics.curve_lock_absolute_mean(graph, x, y,
    { length = 10, name = "curve_lock_absolute_mean" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve lock absolute mean")
  assert_true(tfa.metrics.CurveLockAbsoluteMean ==
    tfa.metrics.curve_lock_absolute_mean)
end)

test("curve_lock_range_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clrl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clrl_y",
    "float32")
  local output = tfa.losses.curve_lock_range_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_range_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock range loss")
  assert_true(tfa.losses.CurveLockRangeLoss == tfa.losses.curve_lock_range_loss)
end)

test("curve_lock_energy_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clenl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clenl_y",
    "float32")
  local output = tfa.losses.curve_lock_energy_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_energy_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock energy loss")
  assert_true(tfa.losses.CurveLockEnergyLoss ==
    tfa.losses.curve_lock_energy_loss)
end)

test("curve_lock_mad_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clmdl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clmdl_y",
    "float32")
  local output = tfa.losses.curve_lock_mad_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_mad_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock MAD loss")
  assert_true(tfa.losses.CurveLockMADLoss == tfa.losses.curve_lock_mad_loss)
end)

test("curve_lock_cv_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clcvl_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clcvl_y",
    "float32")
  local output = tfa.losses.curve_lock_cv_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_cv_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock CV loss")
  assert_true(tfa.losses.CurveLockCVLoss == tfa.losses.curve_lock_cv_loss)
end)

test("curve_lock_absolute_mean_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "claml_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "claml_y",
    "float32")
  local output = tfa.losses.curve_lock_absolute_mean_loss(graph, x, y, y,
    { length = 10, name = "curve_lock_absolute_mean_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve lock absolute mean loss")
  assert_true(tfa.losses.CurveLockAbsoluteMeanLoss ==
    tfa.losses.curve_lock_absolute_mean_loss)
end)

test("curve_lock_l1_regularization_loss averages absolute locks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "cll1_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "cll1_y",
    "float32")
  local output = tfa.losses.curve_lock_l1_regularization_loss(graph, x, y,
    { length = 10, name = "curve_lock_l1_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change / 2, 1e-6, "curve lock L1 regularization")
  assert_true(tfa.losses.CurveLockL1RegularizationLoss ==
    tfa.losses.curve_lock_l1_regularization_loss)
end)

test("curve_lock_l2_regularization_loss averages squared locks", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "cll2_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "cll2_y",
    "float32")
  local output = tfa.losses.curve_lock_l2_regularization_loss(graph, x, y,
    { length = 10, name = "curve_lock_l2_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change * change / 2, 1e-6, "curve lock L2 regularization")
  assert_true(tfa.losses.CurveLockL2RegularizationLoss ==
    tfa.losses.curve_lock_l2_regularization_loss)
end)

test("curve_lock_euclidean_regularization_loss computes lock norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "cleu_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "cleu_y",
    "float32")
  local output = tfa.losses.curve_lock_euclidean_regularization_loss(graph, x,
    y, { length = 10, name = "curve_lock_euclidean_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve lock Euclidean regularization")
  assert_true(tfa.losses.CurveLockEuclideanRegularizationLoss ==
    tfa.losses.curve_lock_euclidean_regularization_loss)
end)

test("curve_lock_max_regularization_loss returns maximum absolute lock", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clmx_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clmx_y",
    "float32")
  local output = tfa.losses.curve_lock_max_regularization_loss(graph, x, y,
    { length = 10, name = "curve_lock_max_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve lock max regularization")
  assert_true(tfa.losses.CurveLockMaxRegularizationLoss ==
    tfa.losses.curve_lock_max_regularization_loss)
end)

test("curve_lock_range_regularization_loss measures lock range", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 }, "clrg2_x",
    "float32")
  local y = tf.constant(graph, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12 }, "clrg2_y",
    "float32")
  local output = tfa.losses.curve_lock_range_regularization_loss(graph, x, y,
    { length = 10, name = "curve_lock_range_reg" })
  local value = run(graph, {}, output)
  local change = math.sqrt(5) - math.sqrt(2)
  near(value, change, 1e-6, "curve lock range regularization")
  assert_true(tfa.losses.CurveLockRangeRegularizationLoss ==
    tfa.losses.curve_lock_range_regularization_loss)
end)

test("curve_absolute_area returns absolute polygon area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "caa_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "caa_y", "float32")
  local output = tfa.metrics.curve_absolute_area(graph, x, y,
    { length = 4, name = "curve_absolute_area" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve absolute area")
  assert_true(tfa.metrics.CurveAbsoluteArea ==
    tfa.metrics.curve_absolute_area)
end)

test("curve_bbox_fill_ratio measures area over bounding box", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cbfr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbfr_y", "float32")
  local output = tfa.metrics.curve_bbox_fill_ratio(graph, x, y,
    { length = 4, name = "curve_bbox_fill_ratio" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox fill ratio")
  assert_true(tfa.metrics.CurveBBoxFillRatio ==
    tfa.metrics.curve_bbox_fill_ratio)
end)

test("curve_chord_diagonal_ratio measures chord over bbox diagonal", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "ccdr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccdr_y", "float32")
  local output = tfa.metrics.curve_chord_diagonal_ratio(graph, x, y,
    { length = 4, name = "curve_chord_diagonal_ratio" })
  local value = run(graph, {}, output)
  near(value, 1 / math.sqrt(2), 1e-6, "curve chord diagonal ratio")
  assert_true(tfa.metrics.CurveChordDiagonalRatio ==
    tfa.metrics.curve_chord_diagonal_ratio)
end)

test("curve_length_perimeter_ratio measures length over bbox perimeter", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "clpr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "clpr_y", "float32")
  local output = tfa.metrics.curve_length_perimeter_ratio(graph, x, y,
    { length = 4, name = "curve_length_perimeter_ratio" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6, "curve length perimeter ratio")
  assert_true(tfa.metrics.CurveLengthPerimeterRatio ==
    tfa.metrics.curve_length_perimeter_ratio)
end)

test("curve_length_diagonal_ratio measures length over bbox diagonal", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cldr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cldr_y", "float32")
  local output = tfa.metrics.curve_length_diagonal_ratio(graph, x, y,
    { length = 4, name = "curve_length_diagonal_ratio" })
  local value = run(graph, {}, output)
  near(value, 3 / math.sqrt(2), 1e-6, "curve length diagonal ratio")
  assert_true(tfa.metrics.CurveLengthDiagonalRatio ==
    tfa.metrics.curve_length_diagonal_ratio)
end)

test("curve_absolute_area_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "caal_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "caal_y", "float32")
  local output = tfa.losses.curve_absolute_area_loss(graph, x, y, y,
    { length = 4, name = "curve_absolute_area_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve absolute area loss")
  assert_true(tfa.losses.CurveAbsoluteAreaLoss ==
    tfa.losses.curve_absolute_area_loss)
end)

test("curve_bbox_fill_ratio_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cbfrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbfrl_y", "float32")
  local output = tfa.losses.curve_bbox_fill_ratio_loss(graph, x, y, y,
    { length = 4, name = "curve_bbox_fill_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bbox fill ratio loss")
  assert_true(tfa.losses.CurveBBoxFillRatioLoss ==
    tfa.losses.curve_bbox_fill_ratio_loss)
end)

test("curve_chord_diagonal_ratio_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "ccdrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccdrl_y", "float32")
  local output = tfa.losses.curve_chord_diagonal_ratio_loss(graph, x, y, y,
    { length = 4, name = "curve_chord_diagonal_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve chord diagonal ratio loss")
  assert_true(tfa.losses.CurveChordDiagonalRatioLoss ==
    tfa.losses.curve_chord_diagonal_ratio_loss)
end)

test("curve_length_perimeter_ratio_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "clprl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "clprl_y", "float32")
  local output = tfa.losses.curve_length_perimeter_ratio_loss(graph, x, y, y,
    { length = 4, name = "curve_length_perimeter_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve length perimeter ratio loss")
  assert_true(tfa.losses.CurveLengthPerimeterRatioLoss ==
    tfa.losses.curve_length_perimeter_ratio_loss)
end)

test("curve_length_diagonal_ratio_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cldrl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cldrl_y", "float32")
  local output = tfa.losses.curve_length_diagonal_ratio_loss(graph, x, y, y,
    { length = 4, name = "curve_length_diagonal_ratio_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve length diagonal ratio loss")
  assert_true(tfa.losses.CurveLengthDiagonalRatioLoss ==
    tfa.losses.curve_length_diagonal_ratio_loss)
end)

test("curve_absolute_area_regularization_loss returns absolute area", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "caar_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "caar_y", "float32")
  local output = tfa.losses.curve_absolute_area_regularization_loss(graph, x,
    y, { length = 4, name = "curve_absolute_area_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve absolute area regularization")
  assert_true(tfa.losses.CurveAbsoluteAreaRegularizationLoss ==
    tfa.losses.curve_absolute_area_regularization_loss)
end)

test("curve_bbox_fill_ratio_regularization_loss returns fill ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cbfr2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbfr2_y", "float32")
  local output = tfa.losses.curve_bbox_fill_ratio_regularization_loss(graph, x,
    y, { length = 4, name = "curve_bbox_fill_ratio_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox fill ratio regularization")
  assert_true(tfa.losses.CurveBBoxFillRatioRegularizationLoss ==
    tfa.losses.curve_bbox_fill_ratio_regularization_loss)
end)

test("curve_chord_diagonal_ratio_regularization_loss returns ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "ccdr2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccdr2_y", "float32")
  local output = tfa.losses.curve_chord_diagonal_ratio_regularization_loss(
    graph, x, y, { length = 4, name = "curve_chord_diagonal_ratio_reg" })
  local value = run(graph, {}, output)
  near(value, 1 / math.sqrt(2), 1e-6,
    "curve chord diagonal ratio regularization")
  assert_true(tfa.losses.CurveChordDiagonalRatioRegularizationLoss ==
    tfa.losses.curve_chord_diagonal_ratio_regularization_loss)
end)

test("curve_length_perimeter_ratio_regularization_loss returns ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "clpr2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "clpr2_y", "float32")
  local output = tfa.losses.curve_length_perimeter_ratio_regularization_loss(
    graph, x, y, { length = 4, name = "curve_length_perimeter_ratio_reg" })
  local value = run(graph, {}, output)
  near(value, 0.75, 1e-6,
    "curve length perimeter ratio regularization")
  assert_true(tfa.losses.CurveLengthPerimeterRatioRegularizationLoss ==
    tfa.losses.curve_length_perimeter_ratio_regularization_loss)
end)

test("curve_length_diagonal_ratio_regularization_loss returns ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 1, 1 }, "cldr2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cldr2_y", "float32")
  local output = tfa.losses.curve_length_diagonal_ratio_regularization_loss(
    graph, x, y, { length = 4, name = "curve_length_diagonal_ratio_reg" })
  local value = run(graph, {}, output)
  near(value, 3 / math.sqrt(2), 1e-6,
    "curve length diagonal ratio regularization")
  assert_true(tfa.losses.CurveLengthDiagonalRatioRegularizationLoss ==
    tfa.losses.curve_length_diagonal_ratio_regularization_loss)
end)

test("curve_bbox_center_x returns horizontal bounding-box center", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcx_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcx_y", "float32")
  local output = tfa.metrics.curve_bbox_center_x(graph, x, y,
    { length = 4, name = "curve_bbox_center_x" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox center x")
  assert_true(tfa.metrics.CurveBBoxCenterX == tfa.metrics.curve_bbox_center_x)
end)

test("curve_bbox_center_y returns vertical bounding-box center", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcy_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcy_y", "float32")
  local output = tfa.metrics.curve_bbox_center_y(graph, x, y,
    { length = 4, name = "curve_bbox_center_y" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve bbox center y")
  assert_true(tfa.metrics.CurveBBoxCenterY == tfa.metrics.curve_bbox_center_y)
end)

test("curve_bbox_center_norm returns bounding-box center norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcn_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcn_y", "float32")
  local output = tfa.metrics.curve_bbox_center_norm(graph, x, y,
    { length = 4, name = "curve_bbox_center_norm" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "curve bbox center norm")
  assert_true(tfa.metrics.CurveBBoxCenterNorm ==
    tfa.metrics.curve_bbox_center_norm)
end)

test("curve_centroid_bbox_center_distance returns centroid offset", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "ccbc_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccbc_y", "float32")
  local output = tfa.metrics.curve_centroid_bbox_center_distance(graph, x, y,
    { length = 4, name = "curve_centroid_bbox_center_distance" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve centroid bbox center distance")
  assert_true(tfa.metrics.CurveCentroidBBoxCenterDistance ==
    tfa.metrics.curve_centroid_bbox_center_distance)
end)

test("curve_bbox_eccentricity returns bounding-box eccentricity", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbce_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbce_y", "float32")
  local output = tfa.metrics.curve_bbox_eccentricity(graph, x, y,
    { length = 4, name = "curve_bbox_eccentricity" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.75), 1e-6, "curve bbox eccentricity")
  assert_true(tfa.metrics.CurveBBoxEccentricity ==
    tfa.metrics.curve_bbox_eccentricity)
end)

test("curve_bbox_center_x_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcxl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcxl_y", "float32")
  local output = tfa.losses.curve_bbox_center_x_loss(graph, x, y, y,
    { length = 4, name = "curve_bbox_center_x_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bbox center x loss")
  assert_true(tfa.losses.CurveBBoxCenterXLoss ==
    tfa.losses.curve_bbox_center_x_loss)
end)

test("curve_bbox_center_norm_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbal_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbal_y", "float32")
  local output = tfa.losses.curve_bbox_center_norm_loss(graph, x, y, y,
    { length = 4, name = "curve_bbox_center_norm_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bbox center norm loss")
  assert_true(tfa.losses.CurveBBoxCenterNormLoss ==
    tfa.losses.curve_bbox_center_norm_loss)
end)

test("curve_centroid_bbox_center_distance_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "ccbl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccbl_y", "float32")
  local output = tfa.losses.curve_centroid_bbox_center_distance_loss(graph,
    x, y, y, { length = 4, name = "curve_centroid_bbox_center_distance_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve centroid bbox center distance loss")
  assert_true(tfa.losses.CurveCentroidBBoxCenterDistanceLoss ==
    tfa.losses.curve_centroid_bbox_center_distance_loss)
end)

test("curve_bbox_eccentricity_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcel_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcel_y", "float32")
  local output = tfa.losses.curve_bbox_eccentricity_loss(graph, x, y, y,
    { length = 4, name = "curve_bbox_eccentricity_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve bbox eccentricity loss")
  assert_true(tfa.losses.CurveBBoxEccentricityLoss ==
    tfa.losses.curve_bbox_eccentricity_loss)
end)

test("curve_bbox_center_x_regularization_loss returns center magnitude", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcxr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcxr_y", "float32")
  local output = tfa.losses.curve_bbox_center_x_regularization_loss(graph, x,
    y, { length = 4, name = "curve_bbox_center_x_reg" })
  local value = run(graph, {}, output)
  near(value, 1, 1e-6, "curve bbox center x regularization")
  assert_true(tfa.losses.CurveBBoxCenterXRegularizationLoss ==
    tfa.losses.curve_bbox_center_x_regularization_loss)
end)

test("curve_bbox_center_y_regularization_loss returns vertical center", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcyr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcyr_y", "float32")
  local output = tfa.losses.curve_bbox_center_y_regularization_loss(graph, x,
    y, { length = 4, name = "curve_bbox_center_y_reg" })
  local value = run(graph, {}, output)
  near(value, 0.5, 1e-6, "curve bbox center y regularization")
  assert_true(tfa.losses.CurveBBoxCenterYRegularizationLoss ==
    tfa.losses.curve_bbox_center_y_regularization_loss)
end)

test("curve_bbox_center_norm_regularization_loss returns center norm", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcnr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcnr_y", "float32")
  local output = tfa.losses.curve_bbox_center_norm_regularization_loss(graph,
    x, y, { length = 4, name = "curve_bbox_center_norm_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(1.25), 1e-6, "curve bbox center norm regularization")
  assert_true(tfa.losses.CurveBBoxCenterNormRegularizationLoss ==
    tfa.losses.curve_bbox_center_norm_regularization_loss)
end)

test("curve_centroid_bbox_center_distance_regularization_loss returns offset", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "ccbcr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "ccbcr_y", "float32")
  local output =
    tfa.losses.curve_centroid_bbox_center_distance_regularization_loss(graph,
      x, y, { length = 4, name = "curve_centroid_bbox_center_dist_reg" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve centroid bbox center distance regularization")
  assert_true(tfa.losses.CurveCentroidBBoxCenterDistanceRegularizationLoss ==
    tfa.losses.curve_centroid_bbox_center_distance_regularization_loss)
end)

test("curve_bbox_eccentricity_regularization_loss returns eccentricity", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbcer_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbcer_y", "float32")
  local output = tfa.losses.curve_bbox_eccentricity_regularization_loss(graph,
    x, y, { length = 4, name = "curve_bbox_eccentricity_reg" })
  local value = run(graph, {}, output)
  near(value, math.sqrt(0.75), 1e-6, "curve bbox eccentricity regularization")
  assert_true(tfa.losses.CurveBBoxEccentricityRegularizationLoss ==
    tfa.losses.curve_bbox_eccentricity_regularization_loss)
end)

test("curve_bbox_aspect_ratio_regularization_loss returns aspect ratio", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 0, 2, 2 }, "cbarr_x", "float32")
  local y = tf.constant(graph, { 0, 1, 1, 0 }, "cbarr_y", "float32")
  local output = tfa.losses.curve_bbox_aspect_ratio_regularization_loss(graph,
    x, y, { length = 4, name = "curve_bbox_aspect_ratio_reg" })
  local value = run(graph, {}, output)
  near(value, 2, 1e-6, "curve bbox aspect ratio regularization")
  assert_true(tfa.losses.CurveBBoxAspectRatioRegularizationLoss ==
    tfa.losses.curve_bbox_aspect_ratio_regularization_loss)
end)

test("curve_slope_skewness measures slope asymmetry", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cssk_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cssk_y", "float32")
  local output = tfa.metrics.curve_slope_skewness(graph, x, y,
    { length = 4, name = "curve_slope_skewness" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope skewness")
  assert_true(tfa.metrics.CurveSlopeSkewness ==
    tfa.metrics.curve_slope_skewness)
end)

test("curve_slope_kurtosis measures slope excess kurtosis", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "csku_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "csku_y", "float32")
  local output = tfa.metrics.curve_slope_kurtosis(graph, x, y,
    { length = 4, name = "curve_slope_kurtosis" })
  local value = run(graph, {}, output)
  near(value, -1.5, 1e-5, "curve slope kurtosis")
  assert_true(tfa.metrics.CurveSlopeKurtosis ==
    tfa.metrics.curve_slope_kurtosis)
end)

test("curve_speed_skewness measures speed asymmetry", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cpsk_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cpsk_y", "float32")
  local output = tfa.metrics.curve_speed_skewness(graph, x, y,
    { length = 4, name = "curve_speed_skewness" })
  local value = run(graph, {}, output)
  local s1, s2, s3 = math.sqrt(2), math.sqrt(5), math.sqrt(10)
  local mean = (s1 + s2 + s3) / 3
  local variance = ((s1 - mean) ^ 2 + (s2 - mean) ^ 2 + (s3 - mean) ^ 2) / 3
  local third = ((s1 - mean) ^ 3 + (s2 - mean) ^ 3 + (s3 - mean) ^ 3) / 3
  near(value, third / (math.sqrt(variance) ^ 3), 1e-5,
    "curve speed skewness")
  assert_true(tfa.metrics.CurveSpeedSkewness ==
    tfa.metrics.curve_speed_skewness)
end)

test("curve_speed_kurtosis measures speed excess kurtosis", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cpku_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cpku_y", "float32")
  local output = tfa.metrics.curve_speed_kurtosis(graph, x, y,
    { length = 4, name = "curve_speed_kurtosis" })
  local value = run(graph, {}, output)
  local s1, s2, s3 = math.sqrt(2), math.sqrt(5), math.sqrt(10)
  local mean = (s1 + s2 + s3) / 3
  local variance = ((s1 - mean) ^ 2 + (s2 - mean) ^ 2 + (s3 - mean) ^ 2) / 3
  local fourth = ((s1 - mean) ^ 4 + (s2 - mean) ^ 4 + (s3 - mean) ^ 4) / 3
  near(value, fourth / (variance * variance) - 3, 1e-5,
    "curve speed kurtosis")
  assert_true(tfa.metrics.CurveSpeedKurtosis ==
    tfa.metrics.curve_speed_kurtosis)
end)

test("curve_curvature_skewness measures curvature asymmetry", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "ccsk_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "ccsk_y", "float32")
  local output = tfa.metrics.curve_curvature_skewness(graph, x, y,
    { length = 5, name = "curve_curvature_skewness" })
  local value = run(graph, {}, output)
  near(value, 1 / math.sqrt(2), 1e-5, "curve curvature skewness")
  assert_true(tfa.metrics.CurveCurvatureSkewness ==
    tfa.metrics.curve_curvature_skewness)
end)

test("curve_curvature_kurtosis measures curvature excess kurtosis", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "ccku_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "ccku_y", "float32")
  local output = tfa.metrics.curve_curvature_kurtosis(graph, x, y,
    { length = 5, name = "curve_curvature_kurtosis" })
  local value = run(graph, {}, output)
  near(value, -1.5, 1e-5, "curve curvature kurtosis")
  assert_true(tfa.metrics.CurveCurvatureKurtosis ==
    tfa.metrics.curve_curvature_kurtosis)
end)

test("curve_segment_length_skewness measures length asymmetry", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 3, 6 }, "cslsk_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cslsk_y", "float32")
  local output = tfa.metrics.curve_segment_length_skewness(graph, x, y,
    { length = 4, name = "curve_segment_length_skewness" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-5, "curve segment length skewness")
  assert_true(tfa.metrics.CurveSegmentLengthSkewness ==
    tfa.metrics.curve_segment_length_skewness)
end)

test("curve_segment_length_kurtosis measures length excess kurtosis", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 3, 6 }, "cslku_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cslku_y", "float32")
  local output = tfa.metrics.curve_segment_length_kurtosis(graph, x, y,
    { length = 4, name = "curve_segment_length_kurtosis" })
  local value = run(graph, {}, output)
  near(value, -1.5, 1e-5, "curve segment length kurtosis")
  assert_true(tfa.metrics.CurveSegmentLengthKurtosis ==
    tfa.metrics.curve_segment_length_kurtosis)
end)

test("curve_turning_angle_skewness measures angle asymmetry", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 2, 1 }, "ctask_x", "float32")
  local y = tf.constant(graph, { 0, 0, 0, 1, 1 }, "ctask_y", "float32")
  local output = tfa.metrics.curve_turning_angle_skewness(graph, x, y,
    { length = 5, name = "curve_turning_angle_skewness" })
  local value = run(graph, {}, output)
  near(value, -1 / math.sqrt(2), 1e-5, "curve turning angle skewness")
  assert_true(tfa.metrics.CurveTurningAngleSkewness ==
    tfa.metrics.curve_turning_angle_skewness)
end)

test("curve_turning_angle_kurtosis measures angle excess kurtosis", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 2, 1 }, "ctaku_x", "float32")
  local y = tf.constant(graph, { 0, 0, 0, 1, 1 }, "ctaku_y", "float32")
  local output = tfa.metrics.curve_turning_angle_kurtosis(graph, x, y,
    { length = 5, name = "curve_turning_angle_kurtosis" })
  local value = run(graph, {}, output)
  near(value, -1.5, 1e-5, "curve turning angle kurtosis")
  assert_true(tfa.metrics.CurveTurningAngleKurtosis ==
    tfa.metrics.curve_turning_angle_kurtosis)
end)

test("curve_slope_skewness_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cssl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cssl_y", "float32")
  local output = tfa.losses.curve_slope_skewness_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_skewness_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope skewness loss")
  assert_true(tfa.losses.CurveSlopeSkewnessLoss ==
    tfa.losses.curve_slope_skewness_loss)
end)

test("curve_slope_kurtosis_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cskul_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cskul_y", "float32")
  local output = tfa.losses.curve_slope_kurtosis_loss(graph, x, y, y,
    { length = 4, name = "curve_slope_kurtosis_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve slope kurtosis loss")
  assert_true(tfa.losses.CurveSlopeKurtosisLoss ==
    tfa.losses.curve_slope_kurtosis_loss)
end)

test("curve_speed_skewness_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cpsk2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cpsk2_y", "float32")
  local output = tfa.losses.curve_speed_skewness_loss(graph, x, y, y,
    { length = 4, name = "curve_speed_skewness_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed skewness loss")
  assert_true(tfa.losses.CurveSpeedSkewnessLoss ==
    tfa.losses.curve_speed_skewness_loss)
end)

test("curve_speed_kurtosis_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "cpku2_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "cpku2_y", "float32")
  local output = tfa.losses.curve_speed_kurtosis_loss(graph, x, y, y,
    { length = 4, name = "curve_speed_kurtosis_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve speed kurtosis loss")
  assert_true(tfa.losses.CurveSpeedKurtosisLoss ==
    tfa.losses.curve_speed_kurtosis_loss)
end)

test("curve_curvature_skewness_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3 }, "ccskl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6 }, "ccskl_y", "float32")
  local output = tfa.losses.curve_curvature_skewness_loss(graph, x, y, y,
    { length = 4, name = "curve_curvature_skewness_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature skewness loss")
  assert_true(tfa.losses.CurveCurvatureSkewnessLoss ==
    tfa.losses.curve_curvature_skewness_loss)
end)

test("curve_curvature_kurtosis_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "cckul_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "cckul_y", "float32")
  local output = tfa.losses.curve_curvature_kurtosis_loss(graph, x, y, y,
    { length = 5, name = "curve_curvature_kurtosis_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve curvature kurtosis loss")
  assert_true(tfa.losses.CurveCurvatureKurtosisLoss ==
    tfa.losses.curve_curvature_kurtosis_loss)
end)

test("curve_segment_length_skewness_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "cslskl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "cslskl_y", "float32")
  local output = tfa.losses.curve_segment_length_skewness_loss(graph, x, y, y,
    { length = 5, name = "curve_segment_length_skewness_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length skewness loss")
  assert_true(tfa.losses.CurveSegmentLengthSkewnessLoss ==
    tfa.losses.curve_segment_length_skewness_loss)
end)

test("curve_segment_length_kurtosis_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "cslkul_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "cslkul_y", "float32")
  local output = tfa.losses.curve_segment_length_kurtosis_loss(graph, x, y, y,
    { length = 5, name = "curve_segment_length_kurtosis_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve segment length kurtosis loss")
  assert_true(tfa.losses.CurveSegmentLengthKurtosisLoss ==
    tfa.losses.curve_segment_length_kurtosis_loss)
end)

test("curve_turning_angle_skewness_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "ctaskl_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "ctaskl_y", "float32")
  local output = tfa.losses.curve_turning_angle_skewness_loss(graph, x, y, y,
    { length = 5, name = "curve_turning_angle_skewness_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle skewness loss")
  assert_true(tfa.losses.CurveTurningAngleSkewnessLoss ==
    tfa.losses.curve_turning_angle_skewness_loss)
end)

test("curve_turning_angle_kurtosis_loss is zero for equal curves", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1, 2, 3, 4 }, "ctakul_x", "float32")
  local y = tf.constant(graph, { 0, 1, 3, 6, 11 }, "ctakul_y", "float32")
  local output = tfa.losses.curve_turning_angle_kurtosis_loss(graph, x, y, y,
    { length = 5, name = "curve_turning_angle_kurtosis_loss" })
  local value = run(graph, {}, output)
  near(value, 0, 1e-6, "curve turning angle kurtosis loss")
  assert_true(tfa.losses.CurveTurningAngleKurtosisLoss ==
    tfa.losses.curve_turning_angle_kurtosis_loss)
end)

test("new parity options reject invalid values", function()
  local graph = tf.Graph.new()
  local labels = tf.placeholder(graph, "float32", { 1 }, "newparity_labels")
  local predictions = tf.placeholder(graph, "float32", { 1 },
    "newparity_predictions")
  local input = tf.placeholder(graph, "float32", { 1, 3, 3, 1 },
    "newparity_input")
  local invalid_tau = pcall(tfa.losses.pinball, graph, labels, predictions,
    { tau = 1.5 })
  assert_true(not invalid_tau, "pinball should reject tau outside [0, 1]")
  local invalid_gamma, gamma_error = pcall(
    tfa.losses.sigmoid_focal_crossentropy, graph, labels, predictions,
    { gamma = -1 })
  assert_true(not invalid_gamma,
    "sigmoid focal should reject a negative gamma")
  assert_true(tostring(gamma_error):find("gamma", 1, true) ~= nil)
  local invalid_padding = pcall(tfa.image.median_filter2d, graph, input,
    { padding = "WRAP" })
  assert_true(not invalid_padding,
    "median_filter2d should reject unsupported padding")
  local invalid_depth = pcall(tfa.layers.stochastic_depth, graph, input, input,
    { survival_probability = 2 })
  assert_true(not invalid_depth,
    "stochastic depth should reject survival_probability outside [0, 1]")
  local embeddings = tf.placeholder(graph, "float32", { 1, 2 },
    "newparity_embeddings")
  local invalid_distance = pcall(tfa.losses.triplet_semihard_loss, graph,
    labels, embeddings, { distance_metric = "cosine" })
  assert_true(not invalid_distance,
    "triplet semihard should reject an unknown distance metric")
  local invalid_mode = pcall(tfa.metrics.hamming_loss, graph, predictions,
    labels, { mode = "binary" })
  assert_true(not invalid_mode, "hamming loss should reject an unknown mode")
  local invalid_axis = pcall(tfa.layers.filter_response_normalization, graph,
    input, { input_shape = { 1, 3, 3, 1 }, axis = { 1, 3 } })
  assert_true(not invalid_axis,
    "filter response normalization should reject non-spatial axes")
  local invalid_mean_padding = pcall(tfa.image.mean_filter2d, graph, input,
    { padding = "WRAP" })
  assert_true(not invalid_mean_padding,
    "mean_filter2d should reject unsupported padding")
  local invalid_margin = pcall(tfa.losses.hinge, graph, labels, predictions,
    { margin = -1 })
  assert_true(not invalid_margin, "hinge should reject a negative margin")
  local invalid_epsilon = pcall(tfa.losses.kl_divergence, graph, labels,
    predictions, { epsilon = 0 })
  assert_true(not invalid_epsilon,
    "KL divergence should reject a non-positive epsilon")
  local invalid_precision = pcall(tfa.metrics.precision, graph, predictions,
    labels, { average = "median" })
  assert_true(not invalid_precision,
    "precision should reject an unknown average")
  local invalid_recall = pcall(tfa.metrics.recall, graph, predictions, labels,
    { average = "median" })
  assert_true(not invalid_recall, "recall should reject an unknown average")
  local invalid_sobel_dtype = pcall(tfa.image.sobel_edges, graph, input,
    { dtype = "int32" })
  assert_true(not invalid_sobel_dtype,
    "sobel_edges should reject a non-floating point dtype")
  local invalid_sobel_rank = pcall(tfa.image.sobel_edges, graph, input,
    { input_shape = { 3, 3, 1 } })
  assert_true(not invalid_sobel_rank,
    "sobel_edges should reject a non-rank-4 input shape")
  local invalid_curve = pcall(tfa.metrics.auc, graph, predictions, labels,
    { curve = "lift" })
  assert_true(not invalid_curve, "AUC should reject an unknown curve")
  local invalid_auc_thresholds = pcall(tfa.metrics.auc, graph, predictions,
    labels, { num_thresholds = 1 })
  assert_true(not invalid_auc_thresholds,
    "AUC should require more than one threshold")
  local invalid_sensitivity = pcall(tfa.metrics.sensitivity_at_specificity,
    graph, predictions, labels, 1.5)
  assert_true(not invalid_sensitivity,
    "sensitivity_at_specificity should reject targets outside [0, 1]")
  local invalid_specificity = pcall(tfa.metrics.specificity_at_sensitivity,
    graph, predictions, labels, -0.1)
  assert_true(not invalid_specificity,
    "specificity_at_sensitivity should reject targets outside [0, 1]")
  local invalid_units = pcall(tfa.layers.noisy_dense, graph, input, 0,
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_units,
    "noisy_dense should reject a non-positive unit count")
  local invalid_noise = pcall(tfa.layers.noisy_dense, graph, input, 2,
    { input_shape = { 1, 3, 3, 1 }, noise_kernel = input })
  assert_true(not invalid_noise,
    "noisy_dense should require both kernel and bias noise")
  local invalid_translate = pcall(tfa.image.translate, graph, input, { 1, 0 },
    { interpolation = "cubic" })
  assert_true(not invalid_translate,
    "translate should reject unsupported interpolation")
  local invalid_translate_rank = pcall(tfa.image.translate, graph, input,
    { 1, 0 }, { rank = 5 })
  assert_true(not invalid_translate_rank,
    "translate should reject unsupported image ranks")
  local invalid_par = pcall(tfa.metrics.precision_at_recall, graph,
    predictions, labels, 1.5)
  assert_true(not invalid_par,
    "precision_at_recall should reject targets outside [0, 1]")
  local invalid_rap = pcall(tfa.metrics.recall_at_precision, graph,
    predictions, labels, -0.1)
  assert_true(not invalid_rap,
    "recall_at_precision should reject targets outside [0, 1]")
  local invalid_ord = pcall(tfa.optimizers.ConditionalGradient, graph, nil,
    { { ref = input } }, { ord = "l2" })
  assert_true(not invalid_ord,
    "ConditionalGradient should reject unsupported norms")
  local invalid_hsv_shape = pcall(tfa.image.random_hsv_in_yiq, graph, input,
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_hsv_shape,
    "random_hsv_in_yiq should require three color channels")
  local invalid_hsv_range = pcall(tfa.image.random_hsv_in_yiq, graph, input,
    { input_shape = { 1, 3, 3, 3 }, lower_saturation = 2,
      upper_saturation = 1 })
  assert_true(not invalid_hsv_range,
    "random_hsv_in_yiq should reject inverted saturation ranges")
  local invalid_angle = pcall(tfa.image.rotate, graph, input, { "bad" })
  assert_true(not invalid_angle,
    "rotate should reject non-numeric angles")
  local invalid_poincare = pcall(tfa.layers.poincare_normalize, graph, input,
    { epsilon = 1 })
  assert_true(not invalid_poincare,
    "poincare_normalize should reject epsilon outside (0, 1)")
  local invalid_bilinear = pcall(tfa.image.bilinear_resize, graph, input, 0,
    2)
  assert_true(not invalid_bilinear,
    "bilinear_resize should reject non-positive sizes")
  local invalid_area = pcall(tfa.image.area_resize, graph, input, 2, 2,
    "invalid_area", { dtype = "int32" })
  assert_true(not invalid_area,
    "area_resize should reject integer images")
  local invalid_saturation = pcall(tfa.image.adjust_saturation, graph, input,
    -1)
  assert_true(not invalid_saturation,
    "adjust_saturation should reject negative saturation")
  local invalid_decay = pcall(tfa.optimizers.MovingAverage,
    "gradient_descent", { average_decay = 1.5 })
  assert_true(not invalid_decay,
    "MovingAverage should reject average_decay outside [0, 1]")
  local invalid_start = pcall(tfa.optimizers.MovingAverage,
    "gradient_descent", { start_step = 1.5 })
  assert_true(not invalid_start,
    "MovingAverage should reject non-integer start steps")
  local invalid_frequency = pcall(tfa.activations.snake, graph, input, 0)
  assert_true(not invalid_frequency,
    "snake should reject non-positive frequencies")
  local invalid_tlu = pcall(tfa.layers.tlu, graph, input, {})
  assert_true(not invalid_tlu,
    "TLU should require an input shape")
  local invalid_projection = pcall(tfa.layers.polynomial_crossing, graph,
    input, input, { input_shape = { 1, 3, 3, 1 }, projection_dim = 5 })
  assert_true(not invalid_projection,
    "polynomial_crossing should reject an oversized projection")
  local invalid_sharpness = pcall(tfa.image.sharpness, graph, input, -1)
  assert_true(not invalid_sharpness,
    "sharpness should reject negative factors")
  local invalid_yogi_activation = pcall(tfa.optimizers.Yogi, graph, nil,
    { { ref = input } }, { activation = "relu" })
  assert_true(not invalid_yogi_activation,
    "Yogi should reject unsupported activation functions")
  local invalid_yogi_beta = pcall(tfa.optimizers.Yogi, graph, nil,
    { { ref = input } }, { beta1 = 1 })
  assert_true(not invalid_yogi_beta,
    "Yogi should reject beta1 outside [0, 1)")
  local invalid_transform = pcall(tfa.image.transform, graph, input,
    { 1, 0, 0 })
  assert_true(not invalid_transform,
    "transform should reject rows without eight entries")
  local invalid_output_shape = pcall(tfa.image.transform, graph, input,
    { 1, 0, 0, 0, 1, 0, 0, 0 }, { output_shape = { 0, 2 } })
  assert_true(not invalid_output_shape,
    "transform should reject non-positive output sizes")
  local invalid_cutout = pcall(tfa.image.cutout, graph, input, { 3, 2 },
    { 1, 1 })
  assert_true(not invalid_cutout,
    "cutout should reject odd mask dimensions")
  local invalid_random_cutout = pcall(tfa.image.random_cutout, graph, input,
    { 2, 2 }, { constant_values = math.huge })
  assert_true(not invalid_random_cutout,
    "random_cutout should reject non-finite fill values")
  local invalid_hue = pcall(tfa.image.adjust_hue, graph, input, math.huge)
  assert_true(not invalid_hue,
    "adjust_hue should reject non-finite deltas")
  local invalid_sparsemax = pcall(tfa.layers.sparsemax, graph, input,
    { input_shape = { 1, 3, 3, 1 }, axis = 8 })
  assert_true(not invalid_sparsemax,
    "sparsemax should reject out-of-range axes")
  local invalid_pooling = pcall(tfa.layers.adaptive_average_pooling_2d,
    graph, input, 2, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_pooling,
    "adaptive pooling should reject non-divisible dimensions")
  local invalid_blend = pcall(tfa.image.blend, graph, input, input, -1)
  assert_true(not invalid_blend,
    "blend should reject negative factors")
  local invalid_sgdw = pcall(tfa.optimizers.SGDW, graph, nil,
    { { ref = input } }, { momentum = 1 })
  assert_true(not invalid_sgdw,
    "SGDW should reject momentum outside [0, 1)")
  local invalid_class_id = pcall(tfa.metrics.precision, graph, input, input,
    { class_id = -1 })
  assert_true(not invalid_class_id,
    "precision should reject negative class ids")
  local invalid_pooling_1d = pcall(tfa.layers.adaptive_average_pooling_1d,
    graph, input, 2, { input_shape = { 1, 3, 1 } })
  assert_true(not invalid_pooling_1d,
    "adaptive 1D pooling should reject non-divisible lengths")
  local invalid_hsv_yiq = pcall(tfa.image.adjust_hsv_in_yiq, graph, input,
    0, 1, 1, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_hsv_yiq,
    "adjust_hsv_in_yiq should require three channels")
  local invalid_compose = pcall(tfa.image.compose_transforms, graph,
    { { 1, 0, 0 } })
  assert_true(not invalid_compose,
    "compose_transforms should reject short transform rows")
  local invalid_angles = pcall(tfa.image.angles_to_projective_transforms,
    graph, 0, 0, 2)
  assert_true(not invalid_angles,
    "angles_to_projective_transforms should reject zero dimensions")
  local invalid_lifted = pcall(tfa.losses.lifted, graph, labels, input,
    { margin = -1 })
  assert_true(not invalid_lifted,
    "lifted should reject negative margins")
  local invalid_kappa = pcall(tfa.losses.weighted_kappa, graph, predictions,
    predictions, { num_classes = 4, weightage = "cubic" })
  assert_true(not invalid_kappa,
    "weighted_kappa should reject unsupported weightages")
  local invalid_gamma_value = pcall(tfa.image.adjust_gamma, graph, input, -1)
  assert_true(not invalid_gamma_value,
    "adjust_gamma should reject negative gamma")
  local invalid_contrast = pcall(tfa.image.adjust_contrast, graph, input,
    math.huge)
  assert_true(not invalid_contrast,
    "adjust_contrast should reject non-finite factors")
  local invalid_pooling_3d = pcall(tfa.layers.adaptive_average_pooling_3d,
    graph, input, { 2, 2, 2 }, { input_shape = { 1, 3, 3, 3, 1 } })
  assert_true(not invalid_pooling_3d,
    "adaptive 3D pooling should reject non-divisible dimensions")
  local invalid_netvlad = pcall(tfa.layers.netvlad, graph, input, 2,
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_netvlad,
    "NetVLAD should require a rank-3 input shape")
  local invalid_unpool = pcall(tfa.layers.max_unpooling_2d, graph, input,
    input, { padding = "WRAP" })
  assert_true(not invalid_unpool,
    "MaxUnpooling2D should reject unsupported padding")
  local invalid_snake_layer = pcall(tfa.layers.snake, graph, input,
    { frequency = 0 })
  assert_true(not invalid_snake_layer,
    "Snake layer should reject non-positive frequencies")
  local invalid_brightness = pcall(tfa.image.random_brightness, graph, input,
    -1)
  assert_true(not invalid_brightness,
    "random_brightness should reject negative max_delta")
  local invalid_random_contrast = pcall(tfa.image.random_contrast, graph,
    input, 2, 1)
  assert_true(not invalid_random_contrast,
    "random_contrast should reject inverted bounds")
  local invalid_random_saturation = pcall(tfa.image.random_saturation, graph,
    input, -1, 1)
  assert_true(not invalid_random_saturation,
    "random_saturation should reject negative bounds")
  local invalid_random_hue = pcall(tfa.image.random_hue, graph, input, -1)
  assert_true(not invalid_random_hue,
    "random_hue should reject negative max_delta")
  local invalid_random_crop = pcall(tfa.image.random_crop, graph, input, { 0,
    2 })
  assert_true(not invalid_random_crop,
    "random_crop should reject non-positive sizes")
  local invalid_spp = pcall(tfa.layers.spatial_pyramid_pooling_2d, graph,
    input, {})
  assert_true(not invalid_spp,
    "spatial pyramid pooling should reject empty bins")
  local invalid_tqdm = pcall(tfa.callbacks.TQDMProgressBar,
    { update_per_second = 0 })
  assert_true(not invalid_tqdm,
    "TQDMProgressBar should reject non-positive update rates")
  local invalid_bicubic = pcall(tfa.image.resize_bicubic, graph, input, 0, 2)
  assert_true(not invalid_bicubic,
    "resize_bicubic should reject non-positive sizes")
  local invalid_crop_resize = pcall(tfa.image.crop_and_resize, graph, input,
    { { 0, 0, 1, 1 } }, { 0 }, { 2, 2 }, { method = "cubic" })
  assert_true(not invalid_crop_resize,
    "crop_and_resize should reject unsupported methods")
  local invalid_esn = pcall(tfa.layers.esn, graph, input, 0,
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_esn,
    "ESN should reject non-positive unit counts")
  local invalid_pad_box = pcall(tfa.image.pad_to_bounding_box, graph, input,
    2, 2, 1, 1, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_pad_box,
    "pad_to_bounding_box should reject undersized targets")
  local invalid_crop_box = pcall(tfa.image.crop_to_bounding_box, graph,
    input, 2, 2, 3, 3, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_crop_box,
    "crop_to_bounding_box should reject out-of-range boxes")
  local invalid_resize_pad = pcall(tfa.image.resize_with_pad, graph, input,
    0, 2, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_resize_pad,
    "resize_with_pad should reject non-positive targets")
  local invalid_central_crop = pcall(tfa.image.central_crop, graph, input,
    0, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_central_crop,
    "central_crop should reject fractions outside (0, 1]")
  local invalid_mha = pcall(tfa.layers.multi_head_attention, graph, input,
    input, input, { query_shape = { 1, 3, 3, 1 }, num_heads = 0 })
  assert_true(not invalid_mha,
    "multi_head_attention should reject non-positive heads")
  local invalid_rms = pcall(tfa.layers.rms_normalization, graph, input,
    { epsilon = 0 })
  assert_true(not invalid_rms,
    "rms_normalization should reject non-positive epsilon")
  local invalid_equalize = pcall(tfa.image.equalize, graph, input,
    { bins = 1, input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_equalize,
    "equalize should reject fewer than two bins")
  local invalid_radam = pcall(tfa.optimizers.RectifiedAdam, graph, nil,
    { { ref = input } }, { beta1 = 1 })
  assert_true(not invalid_radam,
    "RectifiedAdam should reject beta1 outside [0, 1)")
  local invalid_top_k = pcall(tfa.metrics.top_k_categorical_accuracy, graph,
    input, input, { k = 0 })
  assert_true(not invalid_top_k,
    "top_k_categorical_accuracy should reject non-positive k")
  local invalid_elu = pcall(tfa.activations.elu, graph, input, math.huge)
  assert_true(not invalid_elu,
    "elu should reject non-finite alpha")
  local invalid_sparse_ce = pcall(tfa.losses.sparse_categorical_crossentropy,
    graph, input, input)
  assert_true(not invalid_sparse_ce,
    "sparse_categorical_crossentropy should require a class count")
  local invalid_huber = pcall(tfa.losses.huber, graph, input, input,
    { delta = 0 })
  assert_true(not invalid_huber,
    "huber should reject non-positive delta")
  local invalid_sparse_focal = pcall(
    tfa.losses.sparse_categorical_focal_crossentropy, graph, input, input)
  assert_true(not invalid_sparse_focal,
    "sparse categorical focal should require a class count")
  local invalid_early_stopping = pcall(tfa.callbacks.EarlyStopping,
    { patience = -1 })
  assert_true(not invalid_early_stopping,
    "EarlyStopping should reject negative patience")
  local invalid_checkpoint = pcall(tfa.callbacks.ModelCheckpoint, "")
  assert_true(not invalid_checkpoint,
    "ModelCheckpoint should require a filepath")
  local invalid_lambda = pcall(tfa.callbacks.LambdaCallback,
    { on_epoch_end = 1 })
  assert_true(not invalid_lambda,
    "LambdaCallback should require function hooks")
  local invalid_gaussian_noise = pcall(tfa.layers.gaussian_noise, graph, input,
    { stddev = -1 })
  assert_true(not invalid_gaussian_noise,
    "gaussian_noise should reject negative stddev")
  local invalid_dropout = pcall(tfa.layers.dropout, graph, input,
    { rate = 1 })
  assert_true(not invalid_dropout,
    "dropout should reject rate one")
  local invalid_rescaling = pcall(tfa.layers.rescaling, graph, input,
    { scale = "x" })
  assert_true(not invalid_rescaling,
    "rescaling should reject non-numeric options")
  local invalid_random_rotate = pcall(tfa.image.random_rotate, graph, input,
    { input_shape = { 1, 3, 3, 1 }, min_angle = 1, max_angle = 0 })
  assert_true(not invalid_random_rotate,
    "random_rotate should reject inverted angle ranges")
  local invalid_random_translate = pcall(tfa.image.random_translate, graph,
    input, { input_shape = { 1, 3, 3, 1 }, max_dx = -1 })
  assert_true(not invalid_random_translate,
    "random_translate should reject negative offsets")
  local invalid_random_shear = pcall(tfa.image.random_shear, graph, input,
    { input_shape = { 1, 3, 3, 1 }, max_shear = 1, axis = "z" })
  assert_true(not invalid_random_shear,
    "random_shear should reject unsupported axes")
  local invalid_random_gamma = pcall(tfa.image.random_gamma, graph, input,
    { min_gamma = 2, max_gamma = 1 })
  assert_true(not invalid_random_gamma,
    "random_gamma should reject inverted ranges")
  local invalid_posterize = pcall(tfa.image.random_posterize, graph, input,
    { bits = 0 })
  assert_true(not invalid_posterize,
    "random_posterize should reject zero bits")
  local invalid_probability = pcall(tfa.image.random_invert, graph, input,
    { probability = 2 })
  assert_true(not invalid_probability,
    "random_invert should reject invalid probabilities")
  local invalid_l1 = pcall(tfa.regularizers.l1, graph, input,
    { factor = -1 })
  assert_true(not invalid_l1,
    "l1 regularizer should reject negative factors")
  local invalid_orthogonal = pcall(tfa.regularizers.orthogonal, graph, input,
    { input_shape = { 3 } })
  assert_true(not invalid_orthogonal,
    "orthogonal regularizer should require rank 2")
  local invalid_group_lasso = pcall(tfa.regularizers.group_lasso, graph,
    input, { groups = 3, input_shape = { 4 } })
  assert_true(not invalid_group_lasso,
    "group_lasso should require groups dividing the last dimension")
  local invalid_elastic = pcall(tfa.regularizers.elastic_net, graph, input,
    { l1_ratio = 2 })
  assert_true(not invalid_elastic,
    "elastic_net should reject l1_ratio outside [0, 1]")
  local invalid_max_norm = pcall(tfa.constraints.max_norm, graph, input, -1)
  assert_true(not invalid_max_norm,
    "max_norm should reject negative bounds")
  local invalid_min_max = pcall(tfa.constraints.min_max_norm, graph, input,
    2, 1)
  assert_true(not invalid_min_max,
    "min_max_norm should reject inverted bounds")
  local invalid_radial = pcall(tfa.constraints.radial, graph, input,
    { input_shape = { 3 } })
  assert_true(not invalid_radial,
    "radial should require rank 2")
  local invalid_pool = pcall(tfa.layers.max_pool2d, graph, input, 0)
  assert_true(not invalid_pool,
    "max_pool2d should reject non-positive windows")
  local invalid_pool_padding = pcall(tfa.layers.avg_pool2d, graph, input, 2,
    { padding = "WRAP" })
  assert_true(not invalid_pool_padding,
    "avg_pool2d should reject unsupported padding")
  local invalid_permute = pcall(tfa.layers.permute, graph, input, { 1, 1 },
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_permute,
    "permute should reject duplicate axes")
  local invalid_repeat = pcall(tfa.layers.repeat_vector, graph, input, 0,
    { input_shape = { 1, 3 } })
  assert_true(not invalid_repeat,
    "repeat_vector should reject non-positive repetitions")
  local invalid_zero_padding = pcall(tfa.layers.zero_padding2d, graph, input,
    -1, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_zero_padding,
    "zero_padding2d should reject negative padding")
  local invalid_box_blur = pcall(tfa.image.box_blur, graph, input,
    { input_shape = { 5, 5, 1 } })
  assert_true(not invalid_box_blur,
    "box_blur should require rank 4")
  local invalid_morphology = pcall(tfa.image.dilate2d, graph, input, 0)
  assert_true(not invalid_morphology,
    "dilate2d should reject non-positive sizes")
  local invalid_threshold = pcall(tfa.image.threshold, graph, input,
    { threshold = math.huge })
  assert_true(not invalid_threshold,
    "threshold should reject non-finite thresholds")
  local invalid_transpose = pcall(tfa.image.transpose_image, graph, input,
    { input_shape = { 2, 2 } })
  assert_true(not invalid_transpose,
    "transpose_image should require rank 3 or 4")
  local invalid_rotate90 = pcall(tfa.image.random_rotate90, graph, input,
    { k = 4 })
  assert_true(not invalid_rotate90,
    "random_rotate90 should reject turns outside 0..3")
  local invalid_merge = pcall(tfa.layers.add, graph, {})
  assert_true(not invalid_merge,
    "add merge layer should reject empty inputs")
  local invalid_subtract = pcall(tfa.layers.subtract, graph,
    { input, input, input })
  assert_true(not invalid_subtract,
    "subtract merge layer should require two inputs")
  local invalid_concat = pcall(tfa.layers.concatenate, graph, { input, input },
    { axis = "x" })
  assert_true(not invalid_concat,
    "concatenate should reject non-integer axes")
  local invalid_noise_stddev = pcall(tfa.image.add_gaussian_noise, graph,
    input, -1)
  assert_true(not invalid_noise_stddev,
    "add_gaussian_noise should reject negative stddev")
  local invalid_salt_pepper = pcall(tfa.image.salt_and_pepper_noise, graph,
    input, 2)
  assert_true(not invalid_salt_pepper,
    "salt_and_pepper_noise should reject amount outside [0, 1]")
  local invalid_spatial_rank = pcall(tfa.layers.spatial_dropout, graph,
    input, { rank = 4, input_shape = { 1, 2, 2, 2, 1 } })
  assert_true(not invalid_spatial_rank,
    "spatial_dropout should reject unsupported ranks")
  local invalid_alpha_rate = pcall(tfa.layers.alpha_dropout, graph, input,
    { rate = 1 })
  assert_true(not invalid_alpha_rate,
    "alpha_dropout should reject rate one")
  local invalid_clip = pcall(tfa.constraints.clip, graph, input, 2, 1)
  assert_true(not invalid_clip,
    "clip should reject inverted bounds")
  local invalid_ball = pcall(tfa.constraints.project_l2_ball, graph, input,
    -1)
  assert_true(not invalid_ball,
    "project_l2_ball should reject negative radii")
  local invalid_mask = pcall(tfa.text.sequence_mask, graph, input, 0)
  assert_true(not invalid_mask,
    "sequence_mask should reject non-positive maxlen")
  local invalid_pad = pcall(tfa.text.pad_sequences, { { 1 } }, 2,
    { padding = "middle" })
  assert_true(not invalid_pad,
    "pad_sequences should reject unsupported padding")
  local invalid_center_crop = pcall(tfa.layers.center_crop, graph, input,
    5, 5, { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_center_crop,
    "center_crop should reject oversized windows")
  local invalid_random_flip = pcall(tfa.layers.random_flip, graph, input,
    { mode = "diagonal" })
  assert_true(not invalid_random_flip,
    "random_flip should reject unsupported modes")
  local invalid_crf_layer = pcall(tfa.layers.crf, graph, input, 0,
    { input_shape = { 1, 3, 3, 1 } })
  assert_true(not invalid_crf_layer,
    "CRF layer should reject non-positive units")
  local invalid_translation = pcall(tfa.layers.random_translation, graph,
    input, { max_dx = -1 })
  assert_true(not invalid_translation,
    "random_translation should reject negative offsets")
  local invalid_pool1d = pcall(tfa.layers.max_pool1d, graph, input, 0,
    { input_shape = { 1, 3, 1 } })
  assert_true(not invalid_pool1d,
    "max_pool1d should reject non-positive pool sizes")
  local invalid_pool3d = pcall(tfa.layers.avg_pool3d, graph, input, { 2, 2 },
    { input_shape = { 1, 2, 2, 2, 1 } })
  assert_true(not invalid_pool3d,
    "avg_pool3d should require three pool dimensions")
  local invalid_cropping = pcall(tfa.layers.cropping1d, graph, input, 5,
    { input_shape = { 1, 3, 1 } })
  assert_true(not invalid_cropping,
    "cropping1d should reject crops larger than the axis")
  local invalid_padding1d = pcall(tfa.layers.zero_padding1d, graph, input, -1,
    { input_shape = { 1, 3, 1 } })
  assert_true(not invalid_padding1d,
    "zero_padding1d should reject negative padding")
  local invalid_clip_norm = pcall(tfa.optimizers.clip_by_norm, graph, input,
    0)
  assert_true(not invalid_clip_norm,
    "clip_by_norm should reject non-positive norms")
  local invalid_accumulation = pcall(tfa.optimizers.gradient_accumulation,
    graph, { input }, { input }, 0)
  assert_true(not invalid_accumulation,
    "gradient_accumulation should reject non-positive steps")
  local invalid_global_pool = pcall(tfa.layers.global_avg_pool, graph, input,
    { input_shape = { 2, 2 }, rank = 2 })
  assert_true(not invalid_global_pool,
    "global_avg_pool should reject unsupported ranks")
  local invalid_psnr = pcall(tfa.image.psnr, graph, input, input,
    { max_value = 0 })
  assert_true(not invalid_psnr,
    "psnr should reject non-positive peak values")
  local invalid_median = pcall(tfa.metrics.median_absolute_error, graph,
    input, input)
  assert_true(not invalid_median,
    "median_absolute_error should require a static shape")
  local invalid_dense = pcall(tfa.layers.dense, graph, input, 0,
    { input_shape = { 2, 3 } })
  assert_true(not invalid_dense,
    "dense should reject non-positive unit counts")
  local invalid_embedding = pcall(tfa.layers.embedding, graph, input, 0, 2)
  assert_true(not invalid_embedding,
    "embedding should reject non-positive dimensions")
  local invalid_conv = pcall(tfa.layers.conv2d, graph, input, 0, 3,
    { input_shape = { 1, 3, 3, 2 } })
  assert_true(not invalid_conv,
    "conv2d should reject non-positive filter counts")
  local invalid_conv1d = pcall(tfa.layers.conv1d, graph, input, 2, 0,
    { input_shape = { 1, 3, 2 } })
  assert_true(not invalid_conv1d,
    "conv1d should reject non-positive kernel sizes")
  local invalid_conv3d = pcall(tfa.layers.conv3d, graph, input, 0, 2,
    { input_shape = { 1, 2, 2, 2, 2 } })
  assert_true(not invalid_conv3d,
    "conv3d should reject non-positive filter counts")
  local invalid_up3d = pcall(tfa.layers.up_sampling3d, graph, input, 0,
    { input_shape = { 1, 2, 2, 2, 2 } })
  assert_true(not invalid_up3d,
    "up_sampling3d should reject non-positive sizes")
  local invalid_mixup = pcall(tfa.image.mixup, graph, input, input,
    { lambda = 2 })
  assert_true(not invalid_mixup,
    "mixup should reject lambda outside [0, 1]")
  local invalid_erase = pcall(tfa.image.erase, graph, input,
    { box = { 0, 0, 5, 5 }, input_shape = { 1, 2, 2, 1 } })
  assert_true(not invalid_erase,
    "erase should reject out-of-range boxes")
  local invalid_tweedie = pcall(tfa.losses.tweedie, graph, input, input,
    { power = 1 })
  assert_true(not invalid_tweedie,
    "tweedie should reject power 1")
  local invalid_adjusted = pcall(tfa.metrics.adjusted_r_square, graph, input,
    input, { input_shape = { 3 }, num_features = 2 })
  assert_true(not invalid_adjusted,
    "adjusted_r_square should reject too many features")
  local invalid_multilabel = pcall(tfa.metrics.multilabel_accuracy, graph,
    input, input, { input_shape = { 4 } })
  assert_true(not invalid_multilabel,
    "multilabel_accuracy should require rank-2 inputs")
  local invalid_tv = pcall(tfa.losses.total_variation, graph, input)
  assert_true(not invalid_tv,
    "total_variation should require a static input_shape")
  local invalid_attention = pcall(tfa.layers.attention, graph, input, input,
    input, { type = "quadratic" })
  assert_true(not invalid_attention,
    "attention should reject unsupported types")
  local invalid_laplacian = pcall(tfa.image.laplacian, graph, input)
  assert_true(not invalid_laplacian,
    "laplacian should require a static input_shape")
  local invalid_positional = pcall(tfa.layers.sinusoidal_positional_encoding,
    graph, 0, 4)
  assert_true(not invalid_positional,
    "positional encoding should reject empty lengths")
  local invalid_padding_mask = pcall(tfa.layers.padding_mask, graph, {})
  assert_true(not invalid_padding_mask,
    "padding_mask should reject empty length lists")
  local invalid_feed_forward = pcall(tfa.layers.feed_forward, graph, input,
    0, { input_shape = { 2, 3, 4 } })
  assert_true(not invalid_feed_forward,
    "feed_forward should reject non-positive units")
  local invalid_encoder = pcall(tfa.layers.transformer_encoder, graph, input,
    { input_shape = { 2, 3, 4 }, layers = 0 })
  assert_true(not invalid_encoder,
    "transformer_encoder should reject non-positive layer counts")
  local invalid_decoder = pcall(tfa.layers.transformer_decoder, graph, input,
    input, { input_shape = { 2, 3, 4 }, encoder_shape = { 2, 3, 4 },
      layers = 0 })
  assert_true(not invalid_decoder,
    "transformer_decoder should reject non-positive layer counts")
  local invalid_hsl = pcall(tfa.image.rgb_to_hsl, graph, input)
  assert_true(not invalid_hsl,
    "rgb_to_hsl should reject inputs without three channels")
  local invalid_rnn_cell = pcall(tfa.layers.rnn_cell, graph, input, nil, 0,
    { input_shape = { 1, 3 } })
  assert_true(not invalid_rnn_cell,
    "rnn_cell should reject non-positive unit counts")
  local invalid_simple_rnn = pcall(tfa.layers.simple_rnn, graph, input, 4,
    { input_shape = { 1, 3 } })
  assert_true(not invalid_simple_rnn,
    "simple_rnn should reject rank-2 inputs")
  local invalid_rnn_dispatch = pcall(tfa.layers.rnn, graph, input, 4,
    { input_shape = { 1, 3, 3 }, cell = "unknown" })
  assert_true(not invalid_rnn_dispatch,
    "rnn should reject unknown cell types")
  local invalid_deep_rnn = pcall(tfa.layers.deep_rnn, graph, input, 4,
    { input_shape = { 1, 3, 3 }, layers = 0 })
  assert_true(not invalid_deep_rnn,
    "deep_rnn should reject non-positive layer counts")
  local invalid_sequence_mask = pcall(tfa.layers.sequence_mask, graph, input,
    0)
  assert_true(not invalid_sequence_mask,
    "sequence_mask should reject non-positive lengths")
  local invalid_masking = pcall(tfa.layers.masking, graph, input,
    { input_shape = { 1, 3 } })
  assert_true(not invalid_masking,
    "masking should reject rank-2 inputs")
  local invalid_sam = pcall(tfa.image.sam, graph, input, input)
  assert_true(not invalid_sam,
    "sam should require a static input_shape")
  local invalid_ergas = pcall(tfa.image.ergas, graph, input, input)
  assert_true(not invalid_ergas,
    "ergas should require a static input_shape")
  local invalid_precision_at_k = pcall(tfa.metrics.precision_at_k, graph,
    input, input, 0, { input_shape = { 2, 4 } })
  assert_true(not invalid_precision_at_k,
    "precision_at_k should reject non-positive k")
  local invalid_ece = pcall(tfa.metrics.expected_calibration_error, graph,
    input, input, { bins = 0 })
  assert_true(not invalid_ece,
    "expected_calibration_error should reject non-positive bins")
  local invalid_alpha_iou = pcall(tfa.losses.alpha_iou, graph, input, input,
    { alpha = 0 })
  assert_true(not invalid_alpha_iou,
    "alpha_iou should reject non-positive alpha")
  local invalid_pixel_accuracy = pcall(tfa.metrics.pixel_accuracy, graph,
    input, input, { num_classes = 0 })
  assert_true(not invalid_pixel_accuracy,
    "pixel_accuracy should reject non-positive class counts")
  local invalid_balanced = pcall(tfa.losses.balanced_crossentropy, graph,
    input, input, { weights = { 1 } })
  assert_true(not invalid_balanced,
    "balanced_crossentropy should require two class weights")
  local invalid_token = pcall(tfa.metrics.token_accuracy, graph, input, input)
  assert_true(not invalid_token,
    "token_accuracy should require an input_shape")
  local invalid_smoothing = pcall(tfa.losses.label_smoothed_crossentropy,
    graph, input, input, { input_shape = { 2, 2 }, smoothing = 1 })
  assert_true(not invalid_smoothing,
    "label_smoothed_crossentropy should reject smoothing >= 1")
  local invalid_zoom = pcall(tfa.image.zoom, graph, input, 0,
    { input_shape = { 1, 4, 4, 1 } })
  assert_true(not invalid_zoom,
    "zoom should reject non-positive factors")
  local invalid_crop_size = pcall(tfa.image.center_crop_to_size, graph, input,
    5, 5, { input_shape = { 1, 4, 4, 1 } })
  assert_true(not invalid_crop_size,
    "center_crop_to_size should reject oversized crops")
  local invalid_tukey = pcall(tfa.losses.tukey_biweight, graph, input, input,
    { c = 0 })
  assert_true(not invalid_tukey,
    "tukey_biweight should reject non-positive scale")
  local invalid_edit_distance = pcall(tfa.metrics.edit_distance, graph, input,
    input)
  assert_true(not invalid_edit_distance,
    "edit_distance should require static shapes")
  local invalid_ctc_decode = pcall(tfa.text.ctc_decode, graph, input, input,
    { method = "unknown" })
  assert_true(not invalid_ctc_decode,
    "ctc_decode should reject unsupported methods")
  local invalid_constant_pad = pcall(tfa.image.pad_constant, graph, input,
    -1, 0, 0, 0, { input_shape = { 1, 2, 2, 1 } })
  assert_true(not invalid_constant_pad,
    "pad_constant should reject negative padding")
  local invalid_crf = pcall(tfa.text.crf_unary_score, graph, input, input,
    input)
  assert_true(not invalid_crf,
    "crf_unary_score should require a static input shape")
  local invalid_flatten = pcall(tfa.layers.flatten, graph, input)
  assert_true(not invalid_flatten,
    "flatten should require a static shape")
  local invalid_initializer_shape = pcall(tfa.initializers.zeros, { -1 })
  assert_true(not invalid_initializer_shape,
    "zeros initializer should reject negative dimensions")
  local invalid_constant = pcall(tfa.initializers.constant, { 2 }, math.huge)
  assert_true(not invalid_constant,
    "constant initializer should reject non-finite values")
  local invalid_glorot = pcall(tfa.initializers.glorot_uniform, { 3 })
  assert_true(not invalid_glorot,
    "glorot_uniform should require rank 2 or higher")
  local invalid_identity = pcall(tfa.initializers.identity, { 2, 3 })
  assert_true(not invalid_identity,
    "identity initializer should require a square shape")
  local invalid_orthogonal_init = pcall(tfa.initializers.orthogonal, { 3 })
  assert_true(not invalid_orthogonal_init,
    "orthogonal initializer should require rank 2")
  local invalid_variance = pcall(tfa.initializers.variance_scaling, { 3, 4 },
    { distribution = "beta" })
  assert_true(not invalid_variance,
    "variance_scaling should reject unsupported distributions")
  local invalid_leaky = pcall(tfa.activations.leaky_relu, graph, input,
    math.huge)
  assert_true(not invalid_leaky,
    "leaky_relu should reject non-finite alpha")
end)

io.write(string.format("\n%d addons tests, %d passed, %d failed\n",
  passed + failed, passed, failed))
if #failures > 0 then
  io.write("\n" .. table.concat(failures, "\n") .. "\n")
  os.exit(1)
end
