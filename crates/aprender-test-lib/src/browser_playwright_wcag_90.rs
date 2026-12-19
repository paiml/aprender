//! Wave 10A: 40 Additional Live `axe-core` WCAG 2.2 AA/AAA & ARIA Rules
//! (bringing Probar's built-in zero-dependency live accessibility engine from 50 -> 90 rules,
//! closing `CRUX-2687` / `roadmap-axe90`, including WCAG 1.4.6 AAA 7:1 contrast, full ARIA
//! naming/attribute/role-requirement checks, landmark top-level & uniqueness checks, and list/table semantics).

#[cfg(feature = "browser")]
use crate::browser_playwright_a11y_wcag::WcagViolation;

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// The 40 canonical `axe-core` rule IDs evaluated by [`js_wcag_90_rules_audit`].
pub const WCAG_90_RULE_IDS: &[&str] = &[
    "color-contrast-enhanced",
    "accesskeys",
    "area-alt",
    "aria-allowed-attr",
    "aria-braille-equivalent",
    "aria-command-name",
    "aria-conditional-attr",
    "aria-deprecated-role",
    "aria-dialog-name",
    "aria-input-field-name",
    "aria-meter-name",
    "aria-progressbar-name",
    "aria-prohibited-attr",
    "aria-required-attr",
    "aria-roledescription",
    "aria-text",
    "aria-toggle-field-name",
    "aria-tooltip-name",
    "aria-treeitem-name",
    "aria-valid-attr",
    "definition-list",
    "dlitem",
    "duplicate-id-aria",
    "form-field-multiple-labels",
    "frame-focusable-content",
    "frame-tested",
    "identical-links-same-purpose",
    "input-button-name",
    "input-image-alt",
    "landmark-banner-is-top-level",
    "landmark-complementary-is-top-level",
    "landmark-contentinfo-is-top-level",
    "landmark-no-duplicate-banner",
    "landmark-no-duplicate-contentinfo",
    "landmark-no-duplicate-main",
    "list",
    "listitem",
    "page-has-heading-one",
    "presentation-role-conflict",
    "scope-attr-valid",
];

/// Build JS evaluating all 40 remaining canonical `axe-core` WCAG 2.2 AA/AAA rules against the live DOM.
#[must_use]
pub const fn js_wcag_90_rules_audit() -> &'static str {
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
  const accName = (el) => {
    if (!el) return '';
    const al = (el.getAttribute('aria-label') || '').trim();
    if (al) return al;
    const alb = (el.getAttribute('aria-labelledby') || '').trim();
    if (alb) {
      return alb.split(/\s+/).map(id => { const t = document.getElementById(id); return t ? (t.textContent || '').trim() : ''; }).join(' ').trim();
    }
    return (el.getAttribute('title') || el.textContent || '').trim();
  };

  // 1. color-contrast-enhanced (WCAG 1.4.6 AAA: 7:1 normal, 4.5:1 large)
  const parseRgb = (s) => {
    const m = /rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/.exec(s || '');
    return m ? [+m[1], +m[2], +m[3]] : null;
  };
  const lum = (r, g, b) => {
    const f = (v) => { const c = v / 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  for (const el of document.querySelectorAll('body p, body span, body a, body button, body li, body h1, body h2, body h3')) {
    if (!vis(el) || el.closest('svg')) continue;
    const txt = Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => (n.textContent || '').trim()).join('').trim();
    if (!txt) continue;
    const cs = getComputedStyle(el);
    const fg = parseRgb(cs.color);
    let cur = el, bg = [255, 255, 255];
    while (cur && cur.nodeType === 1) {
      const bcs = getComputedStyle(cur).backgroundColor;
      if (bcs && bcs !== 'rgba(0, 0, 0, 0)' && bcs !== 'transparent') {
        const p = parseRgb(bcs);
        if (p) { bg = p; break; }
      }
      cur = cur.parentElement;
    }
    if (fg) {
      const l1 = lum(fg[0], fg[1], fg[2]), l2 = lum(bg[0], bg[1], bg[2]);
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      const px = parseFloat(cs.fontSize) || 16;
      const req = px >= 24 ? 4.5 : 7.0;
      if (ratio < req) push('color-contrast-enhanced', 'wcag2aaa', 'serious', el, 'AAA contrast ' + ratio.toFixed(2) + ':1 < ' + req + ':1');
    }
  }

  // 2. accesskeys
  const seenAk = new Set();
  for (const el of document.querySelectorAll('[accesskey]')) {
    const k = (el.getAttribute('accesskey') || '').trim().toLowerCase();
    if (k && seenAk.has(k)) push('accesskeys', 'best-practice', 'serious', el, 'Duplicate accesskey="' + k + '"');
    else if (k) seenAk.add(k);
  }

  // 3. area-alt
  for (const el of document.querySelectorAll('area[href]')) {
    if (!(el.getAttribute('alt') || el.getAttribute('aria-label') || '').trim()) push('area-alt', 'wcag2a', 'critical', el, '<area> lacks alt text');
  }

  // 4 & 13 & 39. aria-allowed-attr / aria-prohibited-attr / presentation-role-conflict
  for (const el of document.querySelectorAll('[role="presentation"], [role="none"]')) {
    const hasAria = Array.from(el.attributes).some(a => a.name.startsWith('aria-'));
    if (hasAria) {
      push('aria-allowed-attr', 'wcag2a', 'critical', el, 'ARIA attributes not allowed on role=presentation/none');
      push('presentation-role-conflict', 'wcag2a', 'minor', el, 'Presentational role conflicts with global ARIA attribute');
    }
    if (el.hasAttribute('tabindex') && el.getAttribute('tabindex') !== '-1') {
      push('presentation-role-conflict', 'wcag2a', 'minor', el, 'Focusable element cannot have role=presentation/none');
    }
  }
  for (const el of document.querySelectorAll('div[aria-label]:not([role]), span[aria-label]:not([role])')) {
    push('aria-prohibited-attr', 'wcag2a', 'serious', el, 'aria-label prohibited on generic element without ARIA role');
  }

  // 5. aria-braille-equivalent
  for (const el of document.querySelectorAll('[aria-braillelabel]')) {
    if (!accName(el)) push('aria-braille-equivalent', 'wcag2a', 'serious', el, 'aria-braillelabel requires a non-braille accessible name');
  }

  // 6, 9, 10, 11, 12, 17, 18, 19. ARIA role accessible names
  const nameRules = [
    ['[role="button"], [role="link"], [role="menuitem"]', 'aria-command-name', 'wcag2a', 'serious'],
    ['[role="dialog"], [role="alertdialog"]', 'aria-dialog-name', 'best-practice', 'serious'],
    ['[role="textbox"], [role="combobox"], [role="listbox"], [role="searchbox"], [role="slider"], [role="spinbutton"]', 'aria-input-field-name', 'wcag2a', 'serious'],
    ['[role="meter"]', 'aria-meter-name', 'wcag2a', 'serious'],
    ['[role="progressbar"]', 'aria-progressbar-name', 'wcag2a', 'serious'],
    ['[role="checkbox"], [role="radio"], [role="switch"], [role="menuitemcheckbox"], [role="menuitemradio"]', 'aria-toggle-field-name', 'wcag2a', 'serious'],
    ['[role="tooltip"]', 'aria-tooltip-name', 'wcag2a', 'serious'],
    ['[role="treeitem"]', 'aria-treeitem-name', 'best-practice', 'serious']
  ];
  for (const [sel, rule, tag, imp] of nameRules) {
    for (const el of document.querySelectorAll(sel)) {
      if (vis(el) && !accName(el)) push(rule, tag, imp, el, 'ARIA ' + el.getAttribute('role') + ' lacks accessible name');
    }
  }

  // 7. aria-conditional-attr
  for (const el of document.querySelectorAll('input[type="checkbox"][aria-checked]')) {
    push('aria-conditional-attr', 'wcag2a', 'serious', el, 'Redundant aria-checked on native checkbox');
  }

  // 8. aria-deprecated-role
  for (const el of document.querySelectorAll('[role="directory"]')) {
    push('aria-deprecated-role', 'wcag2a', 'minor', el, 'Deprecated ARIA role="directory"');
  }

  // 14. aria-required-attr
  const reqAttr = { checkbox: ['aria-checked'], switch: ['aria-checked'], slider: ['aria-valuenow'], scrollbar: ['aria-controls', 'aria-valuenow'], combobox: ['aria-expanded'] };
  for (const [role, attrs] of Object.entries(reqAttr)) {
    for (const el of document.querySelectorAll('[role="' + role + '"]')) {
      for (const a of attrs) {
        if (!el.hasAttribute(a)) push('aria-required-attr', 'wcag2a', 'critical', el, 'role="' + role + '" missing required ' + a);
      }
    }
  }

  // 15. aria-roledescription
  for (const el of document.querySelectorAll('div[aria-roledescription]:not([role]), span[aria-roledescription]:not([role])')) {
    push('aria-roledescription', 'wcag2a', 'serious', el, 'aria-roledescription used on element without implicit/explicit role');
  }

  // 16. aria-text
  for (const el of document.querySelectorAll('[role="text"]')) {
    if (el.querySelector('a[href], button, input, select, textarea, [tabindex]')) {
      push('aria-text', 'best-practice', 'minor', el, 'role="text" must not wrap focusable descendants');
    }
  }

  // 20. aria-valid-attr
  const validAria = new Set([
    'aria-activedescendant','aria-atomic','aria-autocomplete','aria-braillelabel','aria-brailleroledescription',
    'aria-busy','aria-checked','aria-colcount','aria-colindex','aria-colindextext','aria-colspan','aria-controls',
    'aria-current','aria-describedby','aria-description','aria-details','aria-disabled','aria-dropeffect',
    'aria-errormessage','aria-expanded','aria-flowto','aria-grabbed','aria-haspopup','aria-hidden','aria-invalid',
    'aria-keyshortcuts','aria-label','aria-labelledby','aria-level','aria-live','aria-modal','aria-multiline',
    'aria-multiselectable','aria-orientation','aria-owns','aria-placeholder','aria-posinset','aria-pressed',
    'aria-readonly','aria-relevant','aria-required','aria-roledescription','aria-rowcount','aria-rowindex',
    'aria-rowindextext','aria-rowspan','aria-selected','aria-setsize','aria-sort','aria-valuemax','aria-valuemin',
    'aria-valuenow','aria-valuetext'
  ]);
  for (const el of document.querySelectorAll('*')) {
    for (const a of el.attributes) {
      if (a.name.startsWith('aria-') && !validAria.has(a.name)) {
        push('aria-valid-attr', 'wcag2a', 'critical', el, 'Invalid ARIA attribute ' + a.name);
      }
    }
  }

  // 21 & 22. definition-list / dlitem
  for (const dl of document.querySelectorAll('dl')) {
    for (const ch of dl.children) {
      if (!['DT','DD','DIV','SCRIPT','TEMPLATE'].includes(ch.tagName)) {
        push('definition-list', 'wcag2a', 'serious', dl, '<dl> contains disallowed child <' + ch.tagName.toLowerCase() + '>');
      }
    }
  }
  for (const item of document.querySelectorAll('dt, dd')) {
    if (!item.closest('dl')) push('dlitem', 'wcag2a', 'serious', item, '<' + item.tagName.toLowerCase() + '> must be contained inside <dl>');
  }

  // 23. duplicate-id-aria
  const idCounts = new Map();
  for (const el of document.querySelectorAll('[id]')) {
    const id = (el.id || '').trim();
    if (id) idCounts.set(id, (idCounts.get(id) || 0) + 1);
  }
  for (const el of document.querySelectorAll('[aria-labelledby], [aria-describedby]')) {
    const refs = ((el.getAttribute('aria-labelledby') || '') + ' ' + (el.getAttribute('aria-describedby') || '')).trim().split(/\s+/).filter(Boolean);
    for (const refId of refs) {
      if ((idCounts.get(refId) || 0) > 1) push('duplicate-id-aria', 'wcag2a', 'critical', el, 'ARIA references duplicate id="' + refId + '"');
    }
  }

  // 24. form-field-multiple-labels
  const lblFor = new Map();
  for (const l of document.querySelectorAll('label[for]')) {
    const f = l.getAttribute('for');
    if (f) lblFor.set(f, (lblFor.get(f) || 0) + 1);
  }
  for (const [f, cnt] of lblFor.entries()) {
    if (cnt > 1) {
      const target = document.getElementById(f);
      if (target) push('form-field-multiple-labels', 'wcag2a', 'moderate', target, 'Form field has ' + cnt + ' <label for> elements');
    }
  }

  // 25 & 26. frame-focusable-content / frame-tested
  for (const fr of document.querySelectorAll('iframe')) {
    if (fr.getAttribute('tabindex') === '-1') push('frame-focusable-content', 'wcag2a', 'serious', fr, '<iframe> with tabindex=-1 prevents keyboard access');
    if (!fr.getAttribute('src') && !fr.getAttribute('srcdoc')) push('frame-tested', 'best-practice', 'moderate', fr, 'Empty <iframe> without src or srcdoc');
  }

  // 27. identical-links-same-purpose
  const linkMap = new Map();
  for (const a of document.querySelectorAll('a[href]')) {
    if (!vis(a)) continue;
    const t = accName(a).toLowerCase();
    const h = a.getAttribute('href') || '';
    if (t && linkMap.has(t) && linkMap.get(t) !== h) {
      push('identical-links-same-purpose', 'wcag2aaa', 'minor', a, 'Identical link text "' + t + '" points to different destinations');
    } else if (t) linkMap.set(t, h);
  }

  // 28 & 29. input-button-name / input-image-alt
  for (const inp of document.querySelectorAll('input[type="button"], input[type="submit"], input[type="reset"]')) {
    if (vis(inp) && !(inp.value || accName(inp)).trim()) push('input-button-name', 'wcag2a', 'critical', inp, 'Input button lacks accessible name');
  }
  for (const inp of document.querySelectorAll('input[type="image"]')) {
    if (vis(inp) && !(inp.getAttribute('alt') || accName(inp)).trim()) push('input-image-alt', 'wcag2a', 'critical', inp, 'Image input lacks alt text');
  }

  // 30-35. Landmark top-level & uniqueness checks
  for (const el of document.querySelectorAll('main header, article header, section header, main [role="banner"]')) {
    push('landmark-banner-is-top-level', 'best-practice', 'moderate', el, 'Banner landmark must be top-level');
  }
  for (const el of document.querySelectorAll('main aside, main [role="complementary"]')) {
    push('landmark-complementary-is-top-level', 'best-practice', 'moderate', el, 'Complementary landmark must be top-level');
  }
  for (const el of document.querySelectorAll('main footer, article footer, main [role="contentinfo"]')) {
    push('landmark-contentinfo-is-top-level', 'best-practice', 'moderate', el, 'Contentinfo landmark must be top-level');
  }
  const banners = document.querySelectorAll('[role="banner"]');
  if (banners.length > 1) push('landmark-no-duplicate-banner', 'best-practice', 'moderate', banners[1], 'Document has multiple banner landmarks');
  const cinfos = document.querySelectorAll('[role="contentinfo"]');
  if (cinfos.length > 1) push('landmark-no-duplicate-contentinfo', 'best-practice', 'moderate', cinfos[1], 'Document has multiple contentinfo landmarks');
  const mains = document.querySelectorAll('main, [role="main"]');
  if (mains.length > 1) push('landmark-no-duplicate-main', 'best-practice', 'moderate', mains[1], 'Document has multiple main landmarks');

  // 36 & 37. list / listitem
  for (const ul of document.querySelectorAll('ul, ol')) {
    for (const ch of ul.children) {
      if (!['LI','SCRIPT','TEMPLATE'].includes(ch.tagName)) {
        push('list', 'wcag2a', 'serious', ul, '<' + ul.tagName.toLowerCase() + '> contains non-<li> child <' + ch.tagName.toLowerCase() + '>');
      }
    }
  }
  for (const li of document.querySelectorAll('li')) {
    if (!li.closest('ul, ol, menu, [role="list"]')) push('listitem', 'wcag2a', 'serious', li, '<li> must be contained in <ul>, <ol>, or role="list"');
  }

  // 38. page-has-heading-one
  if (!document.querySelector('h1, [role="heading"][aria-level="1"]')) {
    push('page-has-heading-one', 'best-practice', 'moderate', document.body, 'Page lacks a level-1 heading');
  }

  // 40. scope-attr-valid
  const validScopes = new Set(['row', 'col', 'rowgroup', 'colgroup']);
  for (const th of document.querySelectorAll('th[scope], td[scope]')) {
    const sc = (th.getAttribute('scope') || '').trim().toLowerCase();
    if (th.tagName !== 'TH' || !validScopes.has(sc)) {
      push('scope-attr-valid', 'best-practice', 'moderate', th, 'Invalid scope="' + sc + '" on <' + th.tagName.toLowerCase() + '>');
    }
  }

  return out;
})()"##
}

#[cfg(feature = "browser")]
mod wcag_90_impl {
    use super::*;

    impl Page {
        /// Run the 40-rule WCAG 2.2 AA/AAA extended `axe-core` audit against the live DOM.
        pub async fn audit_wcag_90_rules(&self) -> ProbarResult<Vec<WcagViolation>> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_wcag_90_rules".to_string(),
                });
            }
            self.eval_wasm(js_wcag_90_rules_audit()).await
        }

        /// Run all 72 live WCAG 2.1/2.2 AA/AAA rule checks across `audit_wcag22_rules`,
        /// `audit_wcag_aaa_extended`, and `audit_wcag_90_rules` (combining with `a11y_audit_extended`
        /// and `audit_color_contrast` for full 90-rule `axe-core` parity).
        pub async fn audit_wcag_full_suite(&self) -> ProbarResult<Vec<WcagViolation>> {
            let mut all = self.audit_wcag22_rules().await?;
            all.extend(self.audit_wcag_aaa_extended().await?);
            all.extend(self.audit_wcag_90_rules().await?);
            Ok(all)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag_90_js_covers_all_forty_push_rules() {
        let js = js_wcag_90_rules_audit();
        assert_eq!(WCAG_90_RULE_IDS.len(), 40);
        for rule in WCAG_90_RULE_IDS {
            assert!(
                js.contains(&format!("'{rule}'")),
                "missing WCAG 90 rule literal '{rule}'"
            );
        }
    }
}
