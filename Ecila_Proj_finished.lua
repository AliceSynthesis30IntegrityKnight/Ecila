-- Ecila Fast: Full Predictive Intercept & Blackout Task
-- Zero sin/cos/sqrt inside the tick loop (Cayley step + Newton-Raphson norm)

local function ecila_fast(omegas, mu, eta)
    mu, eta = mu or 0.04, eta or 0.003
    local K = #omegas
    local re, im, cr, ci = {}, {}, {}, {}

    for k = 1, K do
        re[k] = 0.5 * math.cos(k * 2.1)
        im[k] = 0.5 * math.sin(k * 2.1)
        cr[k] = math.cos(omegas[k])
        ci[k] = math.sin(omegas[k])
    end

    -- Step one tick: pass number y to learn, or nil to free-run
    local function step(y)
        local y_hat = 0
        for k = 1, K do y_hat = y_hat + re[k] end

        if not y then
            for k = 1, K do
                local r, i, c, s = re[k], im[k], cr[k], ci[k]
                re[k], im[k] = c * r - s * i, s * r + c * i
            end
            return y_hat, 0
        end

        local e = y - y_hat
        local me = mu * e
        local half_ee = 0.5 * eta * e

        for k = 1, K do
            local r, i, c, s = re[k], im[k], cr[k], ci[k]

            local r2 = r * r + i * i
            if r2 < 1e-9 then r2 = 1e-9 end
            local t = -half_ee * i / r2
            local t2 = t * t
            local inv = 1 / (1 + t2)
            local dc, ds = (1 - t2) * inv, (2 * t) * inv
            c, s = c * dc - s * ds, s * dc + c * ds

            local norm = 1.5 - 0.5 * (c * c + s * s)
            c, s = c * norm, s * norm
            cr[k], ci[k] = c, s

            r = r + me
            re[k], im[k] = c * r - s * i, s * r + c * i
        end

        return y_hat, e
    end

    -- Pure unitary lookahead: predict y(t + horizon) without mutating state
    local function lookahead(horizon)
        local pred = 0
        for k = 1, K do
            local r, i, c, s = re[k], im[k], cr[k], ci[k]
            -- After step(), (r, i) is already at t+1, so roll horizon-1 more ticks
            for _ = 2, horizon do
                r, i = c * r - s * i, s * r + c * i
            end
            pred = pred + r
        end
        return pred
    end

    return step, lookahead
end

--------------------------------------------------------------------------------
-- Environment: Multi-tone target + 12-tick motor delay + Sensor Blackout
--------------------------------------------------------------------------------
local DELAY = 12
local step, lookahead = ecila_fast({ 0.05, 0.16, 0.29 }, 0.04, 0.003)

-- Command delay queues (simulating physical actuator latency)
local ecila_queue, reactive_queue = {}, {}
for i = 1, DELAY do
    ecila_queue[i] = 0
    reactive_queue[i] = 0
end

local last_seen = 0
local ecila_err_sum, reactive_err_sum = 0, 0
local eval_ticks = 0

for t = 1, 2000 do
    -- True target position (shifts rhythm at t = 1400)
    local target
    if t < 1400 then
        target = 1.0 * math.cos(0.11 * t) + 0.6 * math.cos(0.23 * t)
    else
        target = 0.9 * math.cos(0.08 * t) + 0.7 * math.cos(0.19 * t)
    end

    -- Total sensor blackout between ticks 1000 and 1200
    local blackout = (t >= 1000 and t <= 1200)
    local sensor = blackout and nil or target
    if sensor then last_seen = sensor end

    -- 1. Ecila updates from sensor (or free-runs if nil) and aims DELAY ticks ahead
    local _, model_err = step(sensor)
    local ecila_cmd = lookahead(DELAY)

    -- 2. Reactive baseline simply chases the last known sensor position
    local reactive_cmd = last_seen

    -- Push commands into the 12-tick physical delay line
    table.insert(ecila_queue, ecila_cmd)
    table.insert(reactive_queue, reactive_cmd)
    local ecila_pos = table.remove(ecila_queue, 1)
    local reactive_pos = table.remove(reactive_queue, 1)

    -- Track physical intercept error after initial warm-up
    if t > 600 then
        ecila_err_sum = ecila_err_sum + math.abs(target - ecila_pos)
        reactive_err_sum = reactive_err_sum + math.abs(target - reactive_pos)
        eval_ticks = eval_ticks + 1
    end

    if t % 200 == 0 or t == 1100 or t == 1450 then
        local tag = blackout and "BLACKOUT" or (t >= 1400 and "NEW-MODE" or "TRACKING")
        print(string.format(
            "t=%4d [%s] | Target=%+.3f | Ecila=%+.3f (err=%.3f) | Reactive=%+.3f (err=%.3f)",
            t, tag, target,
            ecila_pos, math.abs(target - ecila_pos),
            reactive_pos, math.abs(target - reactive_pos)
        ))
    end
end

print(string.format(
    "\nMean Intercept Error (t > 600) -> Ecila Fast: %.4f | Reactive: %.4f",
    ecila_err_sum / eval_ticks,
    reactive_err_sum / eval_ticks
))
