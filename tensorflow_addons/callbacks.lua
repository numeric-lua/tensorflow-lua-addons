local Callbacks = {}

function Callbacks.TimeStopping(seconds)
  if type(seconds) ~= "number" or seconds <= 0 then
    error("TimeStopping requires a positive number of seconds", 2)
  end
  local callback = { seconds = seconds, started = nil, stopped_epoch = nil }
  function callback.on_train_begin()
    callback.started = os.time()
    callback.stopped_epoch = nil
  end
  function callback.on_epoch_end(history, epoch)
    if callback.started and os.time() - callback.started >= callback.seconds then
      history.stop_training = true
      callback.stopped_epoch = epoch
    end
  end
  return callback
end

function Callbacks.TerminateOnNaN()
  local callback = {}
  function callback.on_epoch_end(history)
    for key, values in pairs(history) do
      if type(values) == "table" then
        for _, value in ipairs(values) do
          if type(value) == "number" and
              (value ~= value or value == math.huge or value == -math.huge) then
            history.stop_training = true
            callback.stopped_by = key
            return
          end
        end
      end
    end
  end
  return callback
end

function Callbacks.CSVLogger(path, options)
  options = options or {}
  if type(path) ~= "string" or path == "" then
    error("CSVLogger requires a path", 2)
  end
  local callback = { path = path, header = nil, options = options }
  function callback.on_train_begin(history)
    local keys = {}
    for key in pairs(history or {}) do
      if type(history[key]) == "table" then keys[#keys + 1] = key end
    end
    table.sort(keys)
    callback.header = keys
    local file = assert(io.open(path, "w"))
    file:write(table.concat(keys, ",") .. "\n")
    file:close()
  end
  function callback.on_epoch_end(history)
    if callback.header == nil then callback.on_train_begin(history) end
    local values = {}
    for index, key in ipairs(callback.header) do
      local entries = history[key] or {}
      values[index] = tostring(entries[#entries])
    end
    local file = assert(io.open(path, "a"))
    file:write(table.concat(values, ",") .. "\n")
    file:close()
  end
  return callback
end

function Callbacks.BackupAndRestore(path, options)
  if type(path) ~= "string" or path == "" then
    error("BackupAndRestore requires a path", 2)
  end
  local callback = { path = path, restored = false, saved = false,
    options = options or {} }
  function callback.on_train_begin(_, model)
    local ok = pcall(model.load_training, model, path)
    callback.restored = ok
  end
  function callback.on_epoch_end(_, _, model)
    model:save_training(path)
    callback.saved = true
  end
  return callback
end

-- Lightweight TQDM-style progress callback implemented with plain Lua I/O.
-- It mirrors tfa.callbacks.TQDMProgressBar's lifecycle without a Python or
-- external tqdm dependency.
function Callbacks.TQDMProgressBar(options)
  options = options or {}
  local callback = {
    metrics_separator = options.metrics_separator or " - ",
    metrics_format = options.metrics_format or "{name}: {value:.4f}",
    show_epoch_progress = options.show_epoch_progress ~= false,
    show_overall_progress = options.show_overall_progress ~= false,
    leave_epoch_progress = options.leave_epoch_progress ~= false,
    leave_overall_progress = options.leave_overall_progress ~= false,
    update_per_second = options.update_per_second or 10,
    last_message = nil,
  }
  if type(callback.update_per_second) ~= "number" or
      callback.update_per_second <= 0 then
    error("TQDMProgressBar update_per_second must be positive", 2)
  end
  function callback.on_train_begin(params)
    callback.params = params or {}
    callback.current_epoch = 0
    callback.steps_so_far = 0
    callback.started = os.time()
    if callback.show_overall_progress then
      io.write("Training for " .. tostring(callback.params.epochs or "?") ..
        " epochs\n")
    end
  end
  function callback.on_epoch_begin(epoch)
    callback.current_epoch = epoch
    callback.steps_so_far = 0
    callback.total_steps = callback.params and callback.params.steps or nil
    if callback.show_epoch_progress then
      io.write(string.format("Epoch %d/%s\n", epoch + 1,
        tostring(callback.params and callback.params.epochs or "?")))
    end
  end
  function callback.on_batch_end(batch, logs)
    callback.steps_so_far = batch + 1
    callback.last_logs = logs
  end
  function callback.on_epoch_end(epoch, logs)
    callback.current_epoch = epoch
    callback.last_logs = logs
    local parts = {}
    for key, value in pairs(logs or {}) do
      if type(value) == "number" then
        local formatted = callback.metrics_format:gsub("{name}", key)
        formatted = formatted:gsub("{value:[^}]+}", string.format("%.4f", value))
        formatted = formatted:gsub("{value}", tostring(value))
        parts[#parts + 1] = formatted
      end
    end
    table.sort(parts)
    local message = table.concat(parts, callback.metrics_separator)
    if callback.total_steps ~= nil then
      message = string.format("%d/%d", callback.steps_so_far,
        callback.total_steps) .. callback.metrics_separator .. message
    end
    callback.last_message = message
    if callback.show_epoch_progress then io.write(message .. "\n") end
  end
  function callback.on_train_end()
    callback.elapsed = os.time() - (callback.started or os.time())
    if callback.show_overall_progress then
      io.write(string.format("Training complete in %ds\n", callback.elapsed))
    end
  end
  return callback
end

local function monitored_value(logs, monitor)
  if type(logs) ~= "table" then return nil end
  local value = logs[monitor]
  if type(value) == "number" and value == value then return value end
  return nil
end

local function monitor_mode(options, monitor)
  if options.mode == "min" or options.mode == "max" then return options.mode end
  if monitor:match("acc") or monitor:match("auc") then return "max" end
  return "min"
end

local function is_improvement(value, best, mode, min_delta)
  if best == nil then return true end
  if mode == "max" then return value > best + min_delta end
  return value < best - min_delta
end

-- Records epoch logs into a history table, mirroring keras.callbacks.History.
function Callbacks.History()
  local callback = { history = {}, epochs = {} }
  function callback.on_train_begin(history)
    if type(history) == "table" then callback.history = history end
  end
  function callback.on_epoch_end(epoch, logs)
    callback.epochs[#callback.epochs + 1] = epoch
    for key, value in pairs(logs or {}) do
      if type(value) == "number" then
        callback.history[key] = callback.history[key] or {}
        callback.history[key][#callback.history[key] + 1] = value
      end
    end
  end
  return callback
end

-- Stops training when a monitored metric stops improving.
function Callbacks.EarlyStopping(options)
  options = options or {}
  local monitor = options.monitor or "loss"
  local patience = options.patience or 0
  local min_delta = options.min_delta or 0
  if type(patience) ~= "number" or patience % 1 ~= 0 or patience < 0 then
    error("EarlyStopping patience must be a non-negative integer", 2)
  end
  if type(min_delta) ~= "number" or min_delta < 0 then
    error("EarlyStopping min_delta must be non-negative", 2)
  end
  local mode = monitor_mode(options, monitor)
  local callback = { monitor = monitor, patience = patience,
    min_delta = min_delta, mode = mode, best = nil, wait = 0,
    stopped_epoch = nil, stopped = false }
  function callback.on_train_begin()
    callback.best = nil
    callback.wait = 0
    callback.stopped_epoch = nil
    callback.stopped = false
  end
  function callback.on_epoch_end(epoch, logs)
    local value = monitored_value(logs, monitor)
    if value == nil then return end
    if is_improvement(value, callback.best, mode, min_delta) then
      callback.best = value
      callback.wait = 0
    else
      callback.wait = callback.wait + 1
      if callback.wait > patience then
        callback.stopped = true
        callback.stopped_epoch = epoch
      end
    end
  end
  return callback
end

-- Saves training state when the monitored metric improves.
function Callbacks.ModelCheckpoint(filepath, options)
  options = options or {}
  if type(filepath) ~= "string" or filepath == "" then
    error("ModelCheckpoint requires a filepath", 2)
  end
  local monitor = options.monitor or "loss"
  local mode = monitor_mode(options, monitor)
  local min_delta = options.min_delta or 0
  local save_best_only = options.save_best_only == true
  local callback = { filepath = filepath, monitor = monitor, mode = mode,
    best = nil, saved_path = nil, save_count = 0,
    save_best_only = save_best_only }
  function callback.on_train_begin()
    callback.best = nil
    callback.saved_path = nil
    callback.save_count = 0
  end
  function callback.on_epoch_end(epoch, logs, model)
    local value = monitored_value(logs, monitor)
    if value == nil then return end
    if save_best_only and not is_improvement(value, callback.best, mode,
        min_delta) then
      return
    end
    if model == nil or model.save_training == nil then return end
    if save_best_only then callback.best = value end
    local path = filepath:gsub("{epoch}", tostring(epoch))
    path = path:gsub("{monitor}", tostring(value))
    model:save_training(path)
    callback.saved_path = path
    callback.save_count = callback.save_count + 1
  end
  return callback
end

-- Delegates lifecycle hooks to user-provided Lua functions.
function Callbacks.LambdaCallback(options)
  options = options or {}
  local callback = {}
  local hooks = { "on_train_begin", "on_train_end", "on_epoch_begin",
    "on_epoch_end", "on_batch_begin", "on_batch_end" }
  for _, hook in ipairs(hooks) do
    local handler = options[hook]
    if handler ~= nil and type(handler) ~= "function" then
      error("LambdaCallback " .. hook .. " must be a function", 2)
    end
    callback[hook] = function(...)
      if handler ~= nil then return handler(...) end
    end
  end
  return callback
end

-- Simple dependency-free progress logger compatible with the callback
-- lifecycle used by this project.
function Callbacks.ProgbarLogger(options)
  options = options or {}
  local verbose = options.verbose ~= false
  local callback = { verbose = verbose, batches = 0, epoch = 0,
    last_message = nil }
  function callback.on_train_begin(params)
    callback.params = params or {}
    callback.batches = 0
  end
  function callback.on_epoch_begin(epoch)
    callback.epoch = epoch
    callback.batches = 0
  end
  function callback.on_batch_end(batch)
    callback.batches = batch + 1
    if verbose then
      io.write(string.format("\rEpoch %d: batch %d", callback.epoch + 1,
        callback.batches))
    end
  end
  function callback.on_epoch_end(epoch, logs)
    callback.epoch = epoch
    local parts = {}
    for key, value in pairs(logs or {}) do
      if type(value) == "number" then
        parts[#parts + 1] = string.format("%s: %.4f", key, value)
      end
    end
    table.sort(parts)
    callback.last_message = table.concat(parts, " - ")
    if verbose then io.write("\n" .. callback.last_message .. "\n") end
  end
  return callback
end

-- Applies a user-provided learning-rate schedule at each epoch.
function Callbacks.LearningRateScheduler(schedule, options)
  options = options or {}
  if type(schedule) ~= "function" then
    error("LearningRateScheduler requires a schedule function", 2)
  end
  local initial = options.initial_learning_rate or 0.001
  local callback = { learning_rate = initial, initial_learning_rate = initial,
    schedule = schedule }
  function callback.on_train_begin()
    callback.learning_rate = callback.initial_learning_rate
  end
  function callback.on_epoch_end(epoch, _logs, model)
    local learning_rate = callback.schedule(epoch, callback.learning_rate)
    if type(learning_rate) ~= "number" or learning_rate < 0 then
      error("LearningRateScheduler schedule must return a non-negative number",
        2)
    end
    callback.learning_rate = learning_rate
    if model ~= nil and model.set_learning_rate ~= nil then
      model:set_learning_rate(learning_rate)
    end
  end
  return callback
end

-- Reduces the learning rate when a monitored metric plateaus.
function Callbacks.ReduceLROnPlateau(options)
  options = options or {}
  local monitor = options.monitor or "loss"
  local factor = options.factor or 0.1
  local patience = options.patience or 0
  local minimum = options.min_learning_rate or 0
  if type(factor) ~= "number" or factor <= 0 or factor >= 1 then
    error("ReduceLROnPlateau factor must be in (0, 1)", 2)
  end
  if type(patience) ~= "number" or patience % 1 ~= 0 or patience < 0 then
    error("ReduceLROnPlateau patience must be a non-negative integer", 2)
  end
  local mode = monitor_mode(options, monitor)
  local callback = { monitor = monitor, factor = factor, patience = patience,
    min_learning_rate = minimum, mode = mode,
    learning_rate = options.initial_learning_rate or 0.001,
    initial_learning_rate = options.initial_learning_rate or 0.001,
    best = nil, wait = 0, reductions = 0 }
  function callback.on_train_begin()
    callback.learning_rate = callback.initial_learning_rate
    callback.best = nil
    callback.wait = 0
    callback.reductions = 0
  end
  function callback.on_epoch_end(_epoch, logs, model)
    local value = monitored_value(logs, monitor)
    if value == nil then return end
    if is_improvement(value, callback.best, mode, options.min_delta or 0) then
      callback.best = value
      callback.wait = 0
      return
    end
    callback.wait = callback.wait + 1
    if callback.wait > patience then
      callback.learning_rate = math.max(callback.min_learning_rate,
        callback.learning_rate * factor)
      callback.reductions = callback.reductions + 1
      callback.wait = 0
      if model ~= nil and model.set_learning_rate ~= nil then
        model:set_learning_rate(callback.learning_rate)
      end
    end
  end
  return callback
end

-- Writes scalar metrics to a CSV file for external inspection.
function Callbacks.TensorBoard(log_dir, options)
  options = options or {}
  if type(log_dir) ~= "string" or log_dir == "" then
    error("TensorBoard requires a log directory", 2)
  end
  local path = options.filename or (log_dir .. "/metrics.csv")
  local callback = { log_dir = log_dir, path = path, file = nil,
    rows = 0 }
  function callback.on_train_begin()
    callback.file = assert(io.open(path, "w"))
    callback.file:write("epoch,metric,value\n")
    callback.rows = 0
  end
  function callback.on_epoch_end(epoch, logs)
    if callback.file == nil then return end
    for key, value in pairs(logs or {}) do
      if type(value) == "number" then
        callback.file:write(string.format("%d,%s,%.10g\n", epoch, key, value))
        callback.rows = callback.rows + 1
      end
    end
    callback.file:flush()
  end
  function callback.on_train_end()
    if callback.file ~= nil then
      callback.file:close()
      callback.file = nil
    end
  end
  return callback
end

-- Linearly warms up the learning rate before keeping it constant.
function Callbacks.WarmupScheduler(options)
  options = options or {}
  local base = options.learning_rate or 0.001
  local epochs = options.warmup_epochs or 1
  if type(epochs) ~= "number" or epochs % 1 ~= 0 or epochs < 1 then
    error("WarmupScheduler warmup_epochs must be a positive integer", 2)
  end
  local callback = { learning_rate = 0, base_learning_rate = base,
    warmup_epochs = epochs }
  function callback.on_train_begin()
    callback.learning_rate = 0
  end
  function callback.on_epoch_end(epoch, _logs, model)
    local progress = math.min(1, (epoch + 1) / epochs)
    callback.learning_rate = base * progress
    if model ~= nil and model.set_learning_rate ~= nil then
      model:set_learning_rate(callback.learning_rate)
    end
  end
  return callback
end

-- Cosine annealing between a base and minimum learning rate.
function Callbacks.CosineAnnealingScheduler(options)
  options = options or {}
  local base = options.learning_rate or 0.001
  local minimum = options.min_learning_rate or 0
  local period = options.period or 10
  if type(period) ~= "number" or period <= 0 then
    error("CosineAnnealingScheduler period must be positive", 2)
  end
  local callback = { learning_rate = base, base_learning_rate = base,
    min_learning_rate = minimum, period = period }
  function callback.on_train_begin()
    callback.learning_rate = base
  end
  function callback.on_epoch_end(epoch, _logs, model)
    local progress = math.min(1, epoch / period)
    local factor = 0.5 * (1 + math.cos(math.pi * progress))
    callback.learning_rate = minimum + (base - minimum) * factor
    if model ~= nil and model.set_learning_rate ~= nil then
      model:set_learning_rate(callback.learning_rate)
    end
  end
  return callback
end

return Callbacks
