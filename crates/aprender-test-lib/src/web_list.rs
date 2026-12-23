//! `apr test web`: a list of controls and values, worked in a real Chrome. Green means every
//! listed one was found, reached with Tab and answered, and the page showed no control beyond them.

use crate::{
    chromium_driver::ChromiumDriver,
    driver::{DriverConfig, ProbarDriver},
};
use chromiumoxide::cdp::{
    browser_protocol::{
        log::{self, LogEntryLevel},
        page::AddScriptToEvaluateOnNewDocumentParams,
    },
    js_protocol::runtime::{self, ConsoleApiCalledType, RemoteObject},
};
use futures::{FutureExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fmt,
    time::{Duration, Instant},
};

/// The events whose handler or listener makes an element a control.
macro_rules! events {
    () => {
        "['click','auxclick','dblclick','contextmenu','mousedown','mouseup','pointerdown',\
         'pointerup','touchstart','touchend','keydown','keypress','keyup','change','input']"
    };
}
const HOOK_JS: &str = concat!("(()=>{const E=new Set(", events!(), "),o=EventTarget.prototype.addEventListener;EventTarget.prototype.addEventListener=function(t,...a){if(this instanceof Element&&!/^(html|body)$/i.test(this.tagName)&&E.has(t))this.__aprCtl=1;return o.call(this,t,...a);};})();");
/// Names the controls of the page that the list does not name. A listed selector covers a control
/// only while it matches that one control.
const SCAN_JS: &str = concat!("((sels)=>{const E=", events!(), ",R=new Set(['button','link','checkbox','radio','switch','tab','menuitem','menuitemcheckbox','menuitemradio','treeitem','gridcell','scrollbar','slider','combobox','textbox','option','spinbutton','searchbox']),Q='button,a[href],input,select,textarea,summary,audio[controls],video[controls],[tabindex],[contenteditable]',found=[],own=new Set();for(const e of document.querySelectorAll('*')){if(e.disabled||e.matches(':disabled')||!e.getClientRects().length||getComputedStyle(e).visibility==='hidden')continue;if((e.matches(Q)&&!(e.tagName==='INPUT'&&e.type==='hidden'))||R.has((e.getAttribute('role')||'').trim().toLowerCase())||E.some(t=>typeof e['on'+t]==='function')||e.__aprCtl)found.push(e);}for(const s of sels){try{const m=found.filter(e=>e.matches(s));if(m.length===1)own.add(m[0]);}catch{}}return found.filter(e=>!own.has(e)).map(e=>{const id=e.id?'#'+e.id:'',cl=typeof e.className==='string'&&e.className.trim()?'.'+e.className.trim().split(/\\s+/).join('.'):'',t=(e.textContent||'').trim().replace(/\\s+/g,' ').slice(0,40);return e.tagName.toLowerCase()+id+cl+(t?\" '\"+t+\"'\":'');});})");
/// How long the page is still watched after the last action, in steps of 100 ms.
const SETTLE_STEPS: u32 = 10;
const VIS_JS: &str = "e=>e.getClientRects().length&&getComputedStyle(e).visibility!=='hidden'";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct List {
    pub controls: Vec<Control>,
    #[serde(default)]
    pub values: Vec<ValueItem>,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub name: String,
    pub selector: String,
    pub action: Action,
    #[serde(default)]
    pub value: Option<String>,
    pub expect: Expect,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Click,
    Key,
    Type,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    pub selector: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub attribute: Option<String>,
    #[serde(default)]
    pub equals: Option<String>,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueItem {
    pub name: String,
    pub selector: String,
}
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Tally {
    pub ok: usize,
    pub total: usize,
}
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Line {
    pub kind: &'static str,
    pub name: String,
    pub ok: bool,
    pub why: Option<String>,
}
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Report {
    pub controls: Tally,
    pub values: Tally,
    pub lines: Vec<Line>,
    pub errors: Vec<String>,
    pub passed: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValueState {
    Missing,
    Empty,
    Seen,
}

impl List {
    pub fn parse(yaml: &str) -> Result<Self, String> {
        let list: Self =
            serde_saphyr::from_str(yaml).map_err(|e| format!("invalid list YAML: {e}"))?;
        if list.controls.is_empty() {
            return Err("list must contain at least one control".into());
        }
        let mut names = HashSet::new();
        for n in list
            .controls
            .iter()
            .map(|c| c.name.as_str())
            .chain(list.values.iter().map(|v| v.name.as_str()))
        {
            if !names.insert(n) {
                return Err(format!("duplicate name: {n}"));
            }
        }
        for c in &list.controls {
            if matches!(c.action, Action::Key | Action::Type)
                && c.value.as_deref().is_none_or(str::is_empty)
            {
                return Err(format!(
                    "control '{}': {:?} requires value",
                    c.name, c.action
                ));
            }
            let ok = matches!(
                (&c.expect.text, &c.expect.attribute, &c.expect.equals),
                (Some(_), None, None)
            ) || matches!((&c.expect.text, &c.expect.attribute, &c.expect.equals), (None, Some(a), Some(_)) if !a.is_empty());
            if !ok {
                return Err(format!(
                    "control '{}': expect needs text or attribute+equals",
                    c.name
                ));
            }
        }
        Ok(list)
    }
}
impl Report {
    pub fn build(lines: Vec<Line>, errors: Vec<String>) -> Self {
        let t = |k| Tally {
            ok: lines.iter().filter(|l| l.kind == k && l.ok).count(),
            total: lines.iter().filter(|l| l.kind == k).count(),
        };
        let passed = lines.iter().all(|l| l.ok) && errors.is_empty();
        Self {
            controls: t("control"),
            values: t("value"),
            lines,
            errors,
            passed,
        }
    }
}
impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for l in &self.lines {
            let t = if l.ok { "ok" } else { "FAIL" };
            match &l.why {
                Some(w) => writeln!(f, "{t} {} {}: {w}", l.kind, l.name)?,
                None => writeln!(f, "{t} {} {}", l.kind, l.name)?,
            }
        }
        for e in &self.errors {
            writeln!(f, "error: {e}")?;
        }
        write!(
            f,
            "{} of {} controls, {} of {} values",
            self.controls.ok, self.controls.total, self.values.ok, self.values.total
        )
    }
}

fn check_unique(sel: &str, n: usize) -> Result<(), String> {
    match n {
        1 => Ok(()),
        0 => Err(format!("not found: {sel}")),
        k => Err(format!("selector matches {k} elements")),
    }
}
fn check_expect(e: &Expect, present: bool, got: Option<&str>) -> Result<(), String> {
    if !present {
        return Err(format!("expected {}, it is not on the page", e.selector));
    }
    let (want, ok, saw) = match (&e.text, &e.equals) {
        (Some(t), _) => {
            let s = got.unwrap_or("").trim();
            (t.as_str(), s == t, s)
        }
        (_, Some(v)) => (v.as_str(), got == Some(v.as_str()), got.unwrap_or("")),
        _ => ("", false, ""),
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "expected {} to be '{want}', saw '{saw}'",
            e.selector
        ))
    }
}
fn observe_value(cur: ValueState, n: usize, text: Option<&str>) -> ValueState {
    if cur == ValueState::Seen || n != 1 {
        cur
    } else if text.is_some_and(|t| !t.trim().is_empty()) {
        ValueState::Seen
    } else {
        ValueState::Empty
    }
}
fn value_line(v: &ValueItem, st: ValueState) -> Line {
    let (ok, why) = match st {
        ValueState::Seen => (true, None),
        ValueState::Empty => (false, Some("empty".into())),
        ValueState::Missing => (false, Some(format!("not found: {}", v.selector))),
    };
    Line {
        kind: "value",
        name: v.name.clone(),
        ok,
        why,
    }
}
const fn tab_limit(n: usize) -> usize {
    let m = n.saturating_mul(2).saturating_add(5);
    if m > 200 {
        200
    } else {
        m
    }
}
fn map_key(k: &str) -> &str {
    if k == "Space" {
        " "
    } else {
        k
    }
}
fn fmt_args(args: &[RemoteObject]) -> String {
    let s = args
        .iter()
        .filter_map(|a| {
            a.value
                .as_ref()
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .or_else(|| a.description.clone())
                .or_else(|| a.value.as_ref().map(ToString::to_string))
        })
        .collect::<Vec<_>>()
        .join(" ");
    if s.is_empty() {
        "error".into()
    } else {
        s
    }
}
fn js_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

pub fn run(url: &str, list: &List, chrome: Option<&str>) -> Result<Report, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("no browser runtime: {e}; nothing was measured"))?;
    rt.block_on(async {
        let cfg = DriverConfig {
            element_timeout: Duration::from_secs(3),
            executable_path: chrome.map(str::to_string),
            ..DriverConfig::default()
        };
        let mut drv = ChromiumDriver::launch(cfg)
            .await
            .map_err(|e| format!("no browser: {e}; nothing was measured"))?;
        let (mut ev_c, mut ev_x, mut ev_l) = {
            let (p, nb) = (drv.page(), |e| {
                format!("no browser: {e}; nothing was measured")
            });
            let _ = p.execute(runtime::EnableParams::default()).await;
            let _ = p.execute(log::EnableParams::default()).await;
            let evs = (
                p.event_listener::<runtime::EventConsoleApiCalled>()
                    .await
                    .map_err(&nb)?,
                p.event_listener::<runtime::EventExceptionThrown>()
                    .await
                    .map_err(&nb)?,
                p.event_listener::<log::EventEntryAdded>()
                    .await
                    .map_err(&nb)?,
            );
            p.execute(AddScriptToEvaluateOnNewDocumentParams::new(HOOK_JS))
                .await
                .map_err(&nb)?;
            evs
        };
        if let Err(e) = drv.navigate(url).await {
            let _ = drv.close().await;
            return Err(format!(
                "page did not open ({url}): {e}; nothing was measured"
            ));
        }
        if drv
            .current_url()
            .await
            .is_ok_and(|u| u.starts_with("chrome-error://"))
        {
            let _ = drv.close().await;
            return Err(format!("page did not open ({url}); nothing was measured"));
        }
        let sels = serde_json::to_string(
            &list
                .controls
                .iter()
                .map(|c| c.selector.as_str())
                .collect::<Vec<_>>(),
        )
        .unwrap_or_else(|_| "[]".into());
        let (mut errors, mut seen, mut vals, mut lines) = (
            Vec::new(),
            HashSet::new(),
            vec![ValueState::Missing; list.values.len()],
            Vec::new(),
        );
        scan_page(&drv, &sels, &list.values, &mut vals, &mut seen, &mut errors).await;
        for c in &list.controls {
            let (line, acted) = run_control(&drv, c).await;
            lines.push(line);
            if acted {
                scan_page(&drv, &sels, &list.values, &mut vals, &mut seen, &mut errors).await;
            }
        }
        for _ in 0..SETTLE_STEPS {
            tokio::time::sleep(Duration::from_millis(100)).await;
            scan_page(&drv, &sels, &list.values, &mut vals, &mut seen, &mut errors).await;
        }
        lines.extend(
            list.values
                .iter()
                .zip(vals)
                .map(|(v, st)| value_line(v, st)),
        );
        while let Some(Some(ev)) = ev_c.next().now_or_never() {
            if matches!(
                ev.r#type,
                ConsoleApiCalledType::Error | ConsoleApiCalledType::Assert
            ) {
                errors.push(format!("console: {}", fmt_args(&ev.args)));
            }
        }
        while let Some(Some(ev)) = ev_x.next().now_or_never() {
            let d = &ev.exception_details;
            errors.push(format!(
                "console: {}",
                d.exception
                    .as_ref()
                    .and_then(|o| o.description.as_deref())
                    .unwrap_or(&d.text)
            ));
        }
        while let Some(Some(ev)) = ev_l.next().now_or_never() {
            if matches!(ev.entry.level, LogEntryLevel::Error) {
                errors.push(format!("console: {}", ev.entry.text));
            }
        }
        let _ = drv.close().await;
        Ok(Report::build(lines, errors))
    })
}

async fn scan_page(
    drv: &ChromiumDriver,
    sels: &str,
    values: &[ValueItem],
    states: &mut [ValueState],
    seen: &mut HashSet<String>,
    errors: &mut Vec<String>,
) {
    let scan = drv.execute_js(&format!("{SCAN_JS}({sels})")).await;
    let Some(found) = scan.ok().and_then(|v| v.as_array().cloned()) else {
        errors.push("the page could not be scanned for controls".into());
        return;
    };
    for d in found.iter().filter_map(serde_json::Value::as_str) {
        if seen.insert(d.to_string()) {
            errors.push(format!("control not in the list: {d}"));
        }
    }
    for (v, st) in values.iter().zip(states.iter_mut()) {
        if *st == ValueState::Seen {
            continue;
        }
        let js = format!("(()=>{{const a=[...document.querySelectorAll({})].filter({VIS_JS});return {{n:a.length,t:a.length===1?(a[0].textContent??''):null}};}})()", js_str(&v.selector));
        if let Ok(r) = drv.execute_js(&js).await {
            *st = observe_value(
                *st,
                usize::try_from(r["n"].as_u64().unwrap_or(0)).unwrap_or(0),
                r["t"].as_str(),
            );
        }
    }
}

/// Waits until the selector matches exactly one visible element.
async fn wait_one(drv: &ChromiumDriver, sel: &str) -> Result<(), String> {
    let js = format!(
        "[...document.querySelectorAll({})].filter({VIS_JS}).length",
        js_str(sel)
    );
    let deadline = Instant::now() + drv.config().element_timeout;
    loop {
        let v = drv.execute_js(&js).await.map_err(|e| e.to_string())?;
        let n = usize::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0);
        if n == 1 || Instant::now() >= deadline {
            return check_unique(sel, n);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Presses Tab until the element has the focus.
async fn tab_to(drv: &ChromiumDriver, sel: &str) -> Result<(), String> {
    let total = drv.execute_js("(()=>{document.activeElement?.blur?.();return document.querySelectorAll('*').length;})()").await.map_err(|e| e.to_string())?;
    let total = usize::try_from(total.as_u64().unwrap_or(0)).unwrap_or(0);
    let html = drv
        .page()
        .find_element("html")
        .await
        .map_err(|e| e.to_string())?;
    let js = format!("Boolean(document.activeElement?.matches({}))", js_str(sel));
    for _ in 0..tab_limit(total) {
        html.press_key("Tab").await.map_err(|e| e.to_string())?;
        if drv
            .execute_js(&js)
            .await
            .is_ok_and(|v| v.as_bool() == Some(true))
        {
            return Ok(());
        }
    }
    Err("not reachable with the Tab key".into())
}

async fn act(drv: &ChromiumDriver, c: &Control) -> Result<(), String> {
    let value = c.value.as_deref().unwrap_or("");
    match c.action {
        Action::Click => drv.click(&c.selector).await.map_err(|e| e.to_string()),
        Action::Type => drv
            .type_text(&c.selector, value)
            .await
            .map_err(|e| e.to_string()),
        Action::Key => {
            let el = drv
                .page()
                .find_element(&c.selector)
                .await
                .map_err(|e| e.to_string())?;
            el.press_key(map_key(value))
                .await
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
    }
}

/// Polls until the page answers as the list says.
async fn wait_answer(drv: &ChromiumDriver, e: &Expect, wait: Duration) -> Result<(), String> {
    let read = e.attribute.as_ref().map_or_else(
        || "e.textContent".into(),
        |a| format!("e.getAttribute({})", js_str(a)),
    );
    let js = format!("(()=>{{const e=document.querySelector({});return e?{{p:true,v:{read}}}:{{p:false,v:null}};}})()", js_str(&e.selector));
    let deadline = Instant::now() + wait;
    loop {
        let v = drv.execute_js(&js).await.map_err(|e| e.to_string())?;
        let res = check_expect(e, v["p"].as_bool().unwrap_or(false), v["v"].as_str());
        if res.is_ok() || Instant::now() >= deadline {
            return res;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// One control: found, reached, worked, answered. The flag says that the page was touched.
async fn run_control(drv: &ChromiumDriver, c: &Control) -> (Line, bool) {
    let mut acted = false;
    let res = async {
        wait_one(drv, &c.selector).await?;
        tab_to(drv, &c.selector).await?;
        // An answer that is there before the action says nothing about the control.
        if wait_answer(drv, &c.expect, Duration::ZERO).await.is_ok() {
            let sel = &c.expect.selector;
            return Err(format!(
                "{sel} already answers as expected before the action"
            ));
        }
        acted = true;
        act(drv, c).await?;
        wait_answer(drv, &c.expect, drv.config().element_timeout).await
    }
    .await;
    let line = Line {
        kind: "control",
        name: c.name.clone(),
        ok: res.is_ok(),
        why: res.err(),
    };
    (line, acted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_list_with_text_and_attr_expects() {
        let yaml = r##"
controls:
  - name: add
    selector: "#add"
    action: click
    expect: {selector: "#count", text: "1"}
  - name: toggle
    selector: "#b"
    action: key
    value: Space
    expect: {selector: "#b", attribute: aria-pressed, equals: "true"}
  - name: query
    selector: "#q"
    action: type
    value: hello
    expect: {selector: "#out", text: "hello"}
values:
  - {name: count, selector: "#count"}
"##;
        let list = List::parse(yaml).expect("valid list should parse");
        assert_eq!(list.controls.len(), 3);
        assert_eq!(list.values.len(), 1);
    }

    #[test]
    fn parse_refuses_empty_controls_and_unknown_fields() {
        assert!(List::parse("controls: []\n").is_err());
        assert!(List::parse("values: [{name: a, selector: '#a'}]\n").is_err());
        let unknown = r##"
controls:
  - name: a
    selector: "#a"
    action: click
    extra: 1
    expect: {selector: "#a", text: "1"}
"##;
        assert!(List::parse(unknown).is_err());
    }

    #[test]
    fn parse_refuses_invalid_expect_combinations() {
        for exp in [
            "{selector: '#x'}",
            "{selector: '#x', text: '1', attribute: 'a', equals: '1'}",
            "{selector: '#x', text: '1', attribute: 'a'}",
            "{selector: '#x', text: '1', equals: '1'}",
            "{selector: '#x', attribute: 'a'}",
            "{selector: '#x', equals: '1'}",
            "{selector: '#x', attribute: '', equals: '1'}",
        ] {
            let y = format!("controls:\n  - name: c\n    selector: '#c'\n    action: click\n    expect: {exp}\n");
            assert!(List::parse(&y).is_err(), "expect {exp} must be refused");
        }
    }

    #[test]
    fn parse_refuses_key_or_type_without_value_and_duplicate_names() {
        for act in ["key", "type"] {
            let missing = format!("controls:\n  - name: c\n    selector: '#c'\n    action: {act}\n    expect: {{selector: '#c', text: 'x'}}\n");
            assert!(List::parse(&missing).is_err());
            let empty = format!("controls:\n  - name: c\n    selector: '#c'\n    action: {act}\n    value: ''\n    expect: {{selector: '#c', text: 'x'}}\n");
            assert!(List::parse(&empty).is_err());
        }
        let dup_ctl = "controls:\n  - {name: a, selector: '#1', action: click, expect: {selector: '#x', text: '1'}}\n  - {name: a, selector: '#2', action: click, expect: {selector: '#x', text: '2'}}\n";
        assert!(List::parse(dup_ctl).is_err());
        let dup_val = "controls:\n  - {name: a, selector: '#1', action: click, expect: {selector: '#x', text: '1'}}\nvalues:\n  - {name: a, selector: '#v'}\n";
        assert!(List::parse(dup_val).is_err());
    }

    #[test]
    fn decision_helpers_cover_unique_expect_value_tab_and_key() {
        assert_eq!(check_unique("#a", 1), Ok(()));
        assert_eq!(check_unique("#a", 0), Err("not found: #a".into()));
        assert_eq!(
            check_unique("#a", 3),
            Err("selector matches 3 elements".into())
        );

        let text_exp = Expect {
            selector: "#c".into(),
            text: Some("1".into()),
            attribute: None,
            equals: None,
        };
        assert_eq!(check_expect(&text_exp, true, Some("  1 \n")), Ok(()));
        assert_eq!(
            check_expect(&text_exp, true, Some("0")),
            Err("expected #c to be '1', saw '0'".into())
        );
        assert_eq!(
            check_expect(&text_exp, false, None),
            Err("expected #c, it is not on the page".into())
        );

        let attr_exp = Expect {
            selector: "#b".into(),
            text: None,
            attribute: Some("aria-pressed".into()),
            equals: Some("true".into()),
        };
        assert_eq!(check_expect(&attr_exp, true, Some("true")), Ok(()));
        assert_eq!(
            check_expect(&attr_exp, true, None),
            Err("expected #b to be 'true', saw ''".into())
        );

        let mut st = ValueState::Missing;
        st = observe_value(st, 0, None);
        assert_eq!(st, ValueState::Missing);
        st = observe_value(st, 1, Some("   "));
        assert_eq!(st, ValueState::Empty);
        st = observe_value(st, 1, Some("42"));
        assert_eq!(st, ValueState::Seen);
        st = observe_value(st, 0, None);
        assert_eq!(st, ValueState::Seen);

        let v = ValueItem {
            name: "cnt".into(),
            selector: "#cnt".into(),
        };
        assert!(value_line(&v, ValueState::Seen).ok);
        assert_eq!(
            value_line(&v, ValueState::Empty).why.as_deref(),
            Some("empty")
        );
        assert_eq!(
            value_line(&v, ValueState::Missing).why.as_deref(),
            Some("not found: #cnt")
        );

        assert_eq!(tab_limit(10), 25);
        assert_eq!(tab_limit(500), 200);
        assert_eq!(map_key("Space"), " ");
        assert_eq!(map_key("Enter"), "Enter");
    }

    #[test]
    fn report_pass_fail_and_display() {
        let ok_rep = Report::build(
            vec![
                Line {
                    kind: "control",
                    name: "add".into(),
                    ok: true,
                    why: None,
                },
                Line {
                    kind: "value",
                    name: "count".into(),
                    ok: true,
                    why: None,
                },
            ],
            vec![],
        );
        assert!(ok_rep.passed);
        assert_eq!(ok_rep.controls, Tally { ok: 1, total: 1 });
        assert_eq!(ok_rep.values, Tally { ok: 1, total: 1 });
        let disp = ok_rep.to_string();
        assert!(disp.contains("ok control add"));
        assert!(disp.contains("ok value count"));
        assert!(disp.ends_with("1 of 1 controls, 1 of 1 values"));

        let err_rep = Report::build(
            vec![Line {
                kind: "control",
                name: "add".into(),
                ok: true,
                why: None,
            }],
            vec!["console: boom".into()],
        );
        assert!(!err_rep.passed);
        assert!(err_rep.to_string().contains("console: boom"));

        let fail_rep = Report::build(
            vec![Line {
                kind: "control",
                name: "add".into(),
                ok: false,
                why: Some("not found: #add".into()),
            }],
            vec![],
        );
        assert!(!fail_rep.passed);
        let fd = fail_rep.to_string();
        assert!(fd.contains("FAIL control add: not found: #add"));
        assert!(fd.ends_with("0 of 1 controls, 0 of 0 values"));
    }
}
