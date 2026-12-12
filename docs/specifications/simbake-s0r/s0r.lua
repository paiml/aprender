-- S0R spike: import each hand-written FCPXML into Resolve, report, export as FCPXML 1.10.
local base = arg and arg[1] or "."
local r = bmd.scriptapp("Resolve")
assert(r, "no Resolve connection")
local pm = r:GetProjectManager()
local pname = "SIMBAKE-S0R-scratch-" .. tostring(os.time())
local proj = pm:CreateProject(pname)
assert(proj, "CreateProject failed")
print("PROJECT " .. pname)
local mp = proj:GetMediaPool()

local files = {
  "media-1.13", "media-1.12", "media-1.11",
  "title-1.13", "title-1.12", "title-1.11",
  "title-md65536", "title-md524288", "title-md2097152", "title-md5242880",
}

local function tracks(tl, kind)
  local n = tl:GetTrackCount(kind) or 0
  local out = {}
  for i = 1, n do
    local items = tl:GetItemListInTrack(kind, i) or {}
    local parts = {}
    for _, it in ipairs(items) do
      local nm, st, en, du, lo = it:GetName(), it:GetStart(), it:GetEnd(), it:GetDuration(), it:GetLeftOffset()
      parts[#parts + 1] = string.format("%s[%s-%s d=%s lo=%s]", tostring(nm),
        tostring(st), tostring(en), tostring(du), tostring(lo))
    end
    out[#out + 1] = string.format("%s%d(%d): %s", kind, i, #parts, table.concat(parts, " "))
  end
  return n, out
end

for _, f in ipairs(files) do
  local path = base .. "/fcpxml/" .. f .. ".fcpxml"
  local tl = mp:ImportTimelineFromFile(path, { timelineName = "S0R-" .. f, importSourceClips = true })
  if not tl then
    print("RESULT " .. f .. " IMPORT=nil")
  else
    local fr = tl:GetSetting("timelineFrameRate")
    print(string.format("RESULT %s IMPORT=ok name=%s start=%s end=%s fps=%s", f, tostring(tl:GetName()),
      tostring(tl:GetStartFrame()), tostring(tl:GetEndFrame()), tostring(fr)))
    for _, kind in ipairs({ "video", "audio", "subtitle" }) do
      local n, lines = tracks(tl, kind)
      print(string.format("  %s tracks=%d", kind, n))
      for _, l in ipairs(lines) do print("    " .. l) end
    end
    local markers = tl:GetMarkers() or {}
    for frame, m in pairs(markers) do if type(m) == "table" then print(string.format("  marker@%s name=%s", tostring(frame), tostring(m.name))) end end
    local out = base .. "/export/" .. f .. ".roundtrip.fcpxml"
    local ok = tl:Export(out, r.EXPORT_FCPXML_1_10, r.EXPORT_NONE)
    print("  EXPORT 1.10 -> " .. tostring(ok))
  end
end
print("DONE")
