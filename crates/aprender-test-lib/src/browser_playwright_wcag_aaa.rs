//! Wave 9A: 20 Additional Live WCAG 2.2 AA/AAA & ARIA Structural Rules
//! (bringing Probar's built-in zero-dependency live accessibility engine from 30 -> 50 rules,
//! including WCAG 2.5.8 Target Size 24x24px, `nested-interactive`, `aria-roles`, `meta-refresh`,
//! `scrollable-region-focusable`, `video-caption`, `select-name`, and `svg-img-alt`).

#[cfg(feature = "browser")]
use crate::browser_playwright_a11y_wcag::WcagViolation;

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// The 20 additional canonical `axe-core` rule IDs evaluated by [`js_wcag_aaa_extended_audit`].
pub const WCAG_AAA_RULE_IDS: &[&str] = &[
    "target-size",
    "nested-interactive",
    "aria-roles",
    "aria-required-parent",
    "aria-required-children",
    "duplicate-id-active",
    "image-redundant-alt",
    "scrollable-region-focusable",
    "select-name",
    "svg-img-alt",
    "video-caption",
    "audio-caption",
    "object-alt",
    "meta-refresh",
    "marquee",
    "blink",
    "valid-lang",
    "server-side-image-map",
    "empty-heading",
    "label-title-only",
];

/// Build JS evaluating all 20 WCAG 2.2 AA/AAA & ARIA structural rules against the live DOM.
#[must_use]
pub const fn js_wcag_aaa_extended_audit() -> &'static str {
    r##"(() => {
  const out = [];
  const push = (rule_id, wcag_tag, impact, el, message) => {
    const tag = el && el.tagName ? el.tagName.toLowerCase() : 'document';
    const id = el && el.id ? '#' + el.id : '';
    out.push({ rule_id, wcag_tag, impact, element: tag + id, message });
  };
  const vis = (el) => {
    if (!el) return false;
    if (typeof el.checkVisibility === 'function') {
      return el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
    }
    const cs = getComputedStyle(el);
    return cs.display !== 'none' && cs.visibility !== 'hidden';
  };

  // 1. target-size (WCAG 2.5.8 AA: interactive controls >= 24x24 CSS px)
  for (const el of document.querySelectorAll('button, a[href], input:not([type="hidden"]), select')) {
    if (!vis(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && (r.width < 24 || r.height < 24)) {
      push('target-size', 'wcag22aa', 'serious', el, 'Interactive target ' + Math.round(r.width) + 'x' + Math.round(r.height) + 'px is below 24x24px minimum');
    }
  }

  // 2. nested-interactive (WCAG 4.1.2)
  const interSel = 'a[href], button, input:not([type="hidden"]), select, textarea';
  for (const el of document.querySelectorAll(interSel)) {
    if (!vis(el)) continue;
    if (el.parentElement && el.parentElement.closest(interSel)) {
      push('nested-interactive', 'wcag2a', 'serious', el, 'Interactive control is nested inside another interactive control');
    }
  }

  // 3. aria-roles (WCAG 4.1.2)
  const validRoles = new Set([
    'alert','alertdialog','application','article','banner','blockquote','button','caption','cell','checkbox',
    'code','columnheader','combobox','complementary','contentinfo','definition','deletion','dialog','directory',
    'document','emphasis','feed','figure','form','generic','grid','gridcell','group','heading','img','insertion',
    'link','list','listbox','listitem','log','main','marquee','math','meter','menu','menubar','menuitem',
    'menuitemcheckbox','menuitemradio','navigation','none','note','option','paragraph','presentation','progressbar',
    'radio','radiogroup','region','row','rowgroup','rowheader','scrollbar','search','searchbox','separator',
    'slider','spinbutton','status','strong','subscript','superscript','switch','tab','table','tablist','tabpanel',
    'term','textbox','time','timer','toolbar','tooltip','tree','treegrid','treeitem'
  ]);
  for (const el of document.querySelectorAll('[role]')) {
    const tokens = (el.getAttribute('role') || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (tokens.length === 0 || !tokens.every(t => validRoles.has(t))) {
      push('aria-roles', 'wcag2a', 'critical', el, 'Invalid ARIA role "' + (el.getAttribute('role') || '') + '"');
    }
  }

  // 4. aria-required-parent (WCAG 1.3.1)
  const reqParent = { tab: '[role="tablist"]', listitem: 'ul, ol, [role="list"]', option: 'select, [role="listbox"]', menuitem: '[role="menu"], [role="menubar"]' };
  for (const [role, parentSel] of Object.entries(reqParent)) {
    for (const el of document.querySelectorAll('[role="' + role + '"]')) {
      if (!vis(el)) continue;
      if (!el.parentElement || !el.parentElement.closest(parentSel)) {
        push('aria-required-parent', 'wcag2a', 'critical', el, 'role="' + role + '" must be contained in ' + parentSel);
      }
    }
  }

  // 5. aria-required-children (WCAG 1.3.1)
  const reqChild = { tablist: '[role="tab"]', listbox: '[role="option"], option', menu: '[role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]' };
  for (const [role, childSel] of Object.entries(reqChild)) {
    for (const el of document.querySelectorAll('[role="' + role + '"]')) {
      if (!vis(el)) continue;
      if (!el.querySelector(childSel)) {
        push('aria-required-children', 'wcag2a', 'critical', el, 'role="' + role + '" must contain ' + childSel);
      }
    }
  }

  // 6. duplicate-id-active (WCAG 4.1.1)
  const activeIds = new Map();
  for (const el of document.querySelectorAll('a[id], button[id], input[id], select[id], textarea[id], [tabindex][id]')) {
    const id = (el.id || '').trim();
    if (!id) continue;
    if (activeIds.has(id)) {
      push('duplicate-id-active', 'wcag2a', 'serious', el, 'Duplicate id="' + id + '" on focusable/active element');
    } else {
      activeIds.set(id, el);
    }
  }

  // 7. image-redundant-alt (best-practice)
  for (const img of document.querySelectorAll('a img[alt], button img[alt]')) {
    if (!vis(img)) continue;
    const alt = (img.getAttribute('alt') || '').trim().toLowerCase();
    const parentText = (img.parentElement ? img.parentElement.textContent || '' : '').trim().toLowerCase();
    if (alt && parentText && parentText === alt) {
      push('image-redundant-alt', 'best-practice', 'minor', img, 'Image alt duplicates adjacent link/button text');
    }
  }

  // 8. scrollable-region-focusable (WCAG 2.1.1)
  for (const el of document.querySelectorAll('div, section, pre, ul, ol')) {
    if (!vis(el)) continue;
    const cs = getComputedStyle(el);
    const scrollable = (cs.overflowY === 'auto' || cs.overflowY === 'scroll' || cs.overflowX === 'auto' || cs.overflowX === 'scroll')
      && (el.scrollHeight > el.clientHeight + 2 || el.scrollWidth > el.clientWidth + 2);
    if (scrollable && !el.hasAttribute('tabindex') && !el.querySelector(interSel)) {
      push('scrollable-region-focusable', 'wcag2a', 'serious', el, 'Scrollable region is not keyboard-focusable');
    }
  }

  // 9. select-name (WCAG 4.1.2)
  for (const sel of document.querySelectorAll('select')) {
    if (!vis(sel)) continue;
    const hasLbl = Boolean(sel.getAttribute('aria-label') || sel.getAttribute('aria-labelledby') || sel.closest('label') || (sel.id && document.querySelector('label[for="' + CSS.escape(sel.id) + '"]')));
    if (!hasLbl) push('select-name', 'wcag2a', 'critical', sel, '<select> lacks an accessible name');
  }

  // 10. svg-img-alt (WCAG 1.1.1)
  for (const svg of document.querySelectorAll('svg[role="img"]')) {
    if (!vis(svg)) continue;
    const hasName = Boolean(svg.getAttribute('aria-label') || svg.getAttribute('aria-labelledby') || (svg.querySelector('title') && (svg.querySelector('title').textContent || '').trim()));
    if (!hasName) push('svg-img-alt', 'wcag2a', 'serious', svg, '<svg role="img"> lacks aria-label or <title>');
  }

  // 11. video-caption (WCAG 1.2.2)
  for (const v of document.querySelectorAll('video')) {
    if (!vis(v)) continue;
    if (!v.querySelector('track[kind="captions"], track[kind="subtitles"]')) {
      push('video-caption', 'wcag2a', 'critical', v, '<video> lacks a captions/subtitles <track>');
    }
  }

  // 12. audio-caption (WCAG 1.2.1)
  for (const a of document.querySelectorAll('audio')) {
    if (!vis(a)) continue;
    if (!a.querySelector('track[kind="captions"], track[kind="descriptions"]')) {
      push('audio-caption', 'wcag2a', 'critical', a, '<audio> lacks a captions/descriptions <track>');
    }
  }

  // 13. object-alt (WCAG 1.1.1)
  for (const o of document.querySelectorAll('object')) {
    if (!vis(o)) continue;
    const hasAlt = Boolean(o.getAttribute('aria-label') || o.getAttribute('title') || (o.textContent || '').trim());
    if (!hasAlt) push('object-alt', 'wcag2a', 'serious', o, '<object> lacks fallback text or aria-label');
  }

  // 14. meta-refresh (WCAG 2.2.1: allow instant 0s redirects, flag timed refreshes 0 < s <= 72000)
  for (const m of document.querySelectorAll('meta[http-equiv="refresh" i]')) {
    const c = (m.getAttribute('content') || '').trim();
    const delay = parseFloat(c.split(';')[0]);
    if (Number.isFinite(delay) && delay > 0 && delay <= 72000) {
      push('meta-refresh', 'wcag2a', 'critical', m, 'Timed <meta http-equiv="refresh"> (' + delay + 's) disorients users');
    }
  }

  // 15 & 16. marquee / blink (WCAG 2.2.2)
  for (const el of document.querySelectorAll('marquee')) push('marquee', 'wcag2a', 'serious', el, 'Deprecated <marquee> element violates pause/stop');
  for (const el of document.querySelectorAll('blink')) push('blink', 'wcag2a', 'serious', el, 'Deprecated <blink> element violates pause/stop');

  // 17. valid-lang on subtrees (WCAG 3.1.2)
  for (const el of document.querySelectorAll('body [lang]')) {
    const l = (el.getAttribute('lang') || '').trim();
    if (!/^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})*$/.test(l)) {
      push('valid-lang', 'wcag2aa', 'serious', el, 'Invalid BCP-47 lang="' + l + '" on element');
    }
  }

  // 18. server-side-image-map (WCAG 2.1.1)
  for (const img of document.querySelectorAll('img[ismap]')) {
    push('server-side-image-map', 'wcag2a', 'minor', img, 'Server-side image map (ismap) is not keyboard accessible');
  }

  // 19. empty-heading (best-practice)
  for (const h of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {
    if (!vis(h)) continue;
    const txt = (h.getAttribute('aria-label') || h.textContent || '').trim();
    if (!txt) push('empty-heading', 'best-practice', 'minor', h, 'Visible heading has no discernible text');
  }

  // 20. label-title-only (best-practice)
  for (const inp of document.querySelectorAll('input:not([type="hidden"]):not([type="submit"]):not([type="button"]), textarea')) {
    if (!vis(inp)) continue;
    const hasTitle = Boolean((inp.getAttribute('title') || '').trim());
    const hasVisibleLabel = Boolean(inp.getAttribute('aria-label') || inp.getAttribute('aria-labelledby') || inp.closest('label') || (inp.id && document.querySelector('label[for="' + CSS.escape(inp.id) + '"]')));
    if (hasTitle && !hasVisibleLabel) {
      push('label-title-only', 'best-practice', 'serious', inp, 'Form control relies solely on title attribute without a visible <label>');
    }
  }

  return out;
})()"##
}

#[cfg(feature = "browser")]
mod wcag_aaa_impl {
    use super::*;

    impl Page {
        /// Run the 20-rule WCAG 2.2 AA/AAA & ARIA structural audit against the live DOM.
        pub async fn audit_wcag_aaa_extended(&self) -> ProbarResult<Vec<WcagViolation>> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_wcag_aaa_extended".to_string(),
                });
            }
            self.eval_wasm(js_wcag_aaa_extended_audit()).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag_aaa_js_covers_all_twenty_rules() {
        let js = js_wcag_aaa_extended_audit();
        for rule in WCAG_AAA_RULE_IDS {
            assert!(js.contains(rule), "missing WCAG AAA rule {rule}");
        }
    }
}
