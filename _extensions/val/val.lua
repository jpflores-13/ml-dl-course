--[[
val: put a computed number in the text, so the prose and the figure cannot drift.

  {{< val ctcf.total_ic >}}                   17.15
  {{< val ctcf.total_ic fmt="%.1f" >}}        17.2
  {{< val ctcf.total_ic unit="bits" >}}       17.15 bits
  {{< val ctcf.width unit="bp" >}}            19 bp
  {{< val ctcf.consensus >}}                  TGGCCACCAGGGGGCGCTA   (a string; set as code)
  {{< val name="ctcf.total_ic" >}}            same as the first form

The values come from _generated/values.json, written by _scripts/generate.py.
Keys are looked up by dotted path, so a script can group its numbers:

  { "ctcf": { "width": 19, "total_ic": 17.1528, "consensus": "TGGCCACC..." } }

Formatting, when no fmt= is given:
  integers        printed with no decimal point, with thousands separators
                  above 9999 (49,313)
  other numbers   two decimals (17.15)
  strings         printed as inline code if they look like a sequence or a
                  file name, otherwise as plain text
  true/false      "yes" / "no"

Arguments
  fmt     a Lua string.format spec applied to a number, e.g. "%.3f", "%d"
  unit    appended after a thin space, e.g. "bits", "bp", "%"
  comma   "false" to leave out thousands separators
  code    "true" to force inline code, "false" to force plain text

A missing key renders a visible marker and logs a render warning, so a typo is
caught in review instead of becoming a silent blank.
]]

local values_cache = nil

local function str(v)
  if v == nil then return nil end
  local s = pandoc.utils.stringify(v)
  if s == "" then return nil end
  return s
end

local function project_dir()
  if quarto.project and quarto.project.directory then
    return quarto.project.directory
  end
  return pandoc.system.get_working_directory()
end

local function read_file(path)
  local fh = io.open(path, "r")
  if not fh then return nil end
  local s = fh:read("*a")
  fh:close()
  return s
end

local function values()
  if values_cache ~= nil then return values_cache end
  values_cache = {}
  local s = read_file(project_dir() .. "/_generated/values.json")
  if not s then
    quarto.log.warning("val: _generated/values.json is not there; run quarto render "
      .. "(or _scripts/generate.py) to make it")
    return values_cache
  end
  local ok, data = pcall(quarto.json.decode, s)
  if ok and type(data) == "table" then
    values_cache = data
  else
    quarto.log.warning("val: _generated/values.json is not valid JSON")
  end
  return values_cache
end

-- dotted path: "ctcf.total_ic" -> values["ctcf"]["total_ic"]
local function lookup(path)
  local node = values()
  for part in path:gmatch("[^.]+") do
    if type(node) ~= "table" then return nil end
    local nxt = node[part]
    if nxt == nil and tonumber(part) then
      nxt = node[tonumber(part)]          -- a list index, 1-based
    end
    node = nxt
    if node == nil then return nil end
  end
  return node
end

local function with_commas(s)
  local sign, digits, rest = s:match("^(%-?)(%d+)(.*)$")
  if not digits then return s end
  local out = digits:reverse():gsub("(%d%d%d)", "%1,"):reverse()
  out = out:gsub("^,", "")
  return sign .. out .. rest
end

local function format_number(n, fmt, comma)
  local s
  if fmt then
    local ok, res = pcall(string.format, fmt, n)
    if not ok then
      quarto.log.warning("val: fmt=\"" .. fmt .. "\" is not a usable number format")
      s = tostring(n)
    else
      s = res
    end
  elseif math.type(n) == "integer" or n == math.floor(n) then
    s = string.format("%d", n)
  else
    s = string.format("%.2f", n)
  end
  if comma ~= false and math.abs(n) >= 10000 then
    s = with_commas(s)
  end
  return s
end

-- a bare sequence, an identifier or a path reads better as code
local function looks_like_code(s)
  return s:match("^[ACGTUNacgtun]+$") ~= nil
    or s:match("^[%w_.%-]+%.[%a]+$") ~= nil
    or s:match("^MA%d+%.%d+$") ~= nil
end

local function missing(path)
  quarto.log.warning("val: no value named '" .. path .. "' in _generated/values.json")
  return pandoc.Span(
    { pandoc.Str("[val?"), pandoc.Space(), pandoc.Str(path), pandoc.Str("]") },
    pandoc.Attr("", { "computed-value", "computed-value-missing" },
      { { "title", "This number is not in _generated/values.json yet" } }))
end

local function val(args, kwargs, _meta)
  local path = str(kwargs["name"]) or (args[1] and str(args[1]))
  if not path then
    quarto.log.warning("val: no value name given; use {{< val some.key >}}")
    return missing("(no name)")
  end

  local v = lookup(path)
  if v == nil then return missing(path) end

  local fmt = str(kwargs["fmt"])
  local unit = str(kwargs["unit"])
  local comma = str(kwargs["comma"]) ~= "false"
  local code_arg = str(kwargs["code"])

  local text, as_code
  if type(v) == "number" then
    text, as_code = format_number(v, fmt, comma), false
  elseif type(v) == "boolean" then
    text, as_code = (v and "yes" or "no"), false
  else
    text = tostring(v)
    as_code = looks_like_code(text)
  end
  if code_arg == "true" then as_code = true end
  if code_arg == "false" then as_code = false end

  local inner = as_code and pandoc.Code(text) or pandoc.Str(text)
  local content = { inner }
  if unit then
    -- a thin space, so "19 bp" never breaks across a line
    content[#content + 1] = pandoc.RawInline("html", "&#8239;")
    content[#content + 1] = pandoc.Str(unit)
  end
  return pandoc.Span(content,
    pandoc.Attr("", { "computed-value" }, { { "data-val", path } }))
end

return {
  ["val"] = val,
}
