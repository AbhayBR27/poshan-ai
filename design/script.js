(function () {
  'use strict';

  /* -----------------------------------------
   * 1. App Navigation & View Switching
   * ----------------------------------------- */
  var screenMeta = {
    assess: {
      title: 'Quick Assessment',
      subtitle: 'Community nutrition screening support'
    },
    community: {
      title: 'Community Patterns',
      subtitle: 'Block-level nutrition trends across groups'
    },
    guide: {
      title: 'Guide & Limitations',
      subtitle: 'Reference standards & field screening scope'
    }
  };

  var titleEl = document.getElementById('screen-title');
  var subtitleEl = document.getElementById('screen-subtitle');
  var navTabs = document.querySelectorAll('.nav-tab');
  var views = {
    assess: document.getElementById('view-assess'),
    community: document.getElementById('view-community'),
    guide: document.getElementById('view-guide')
  };

  function switchTab(tabKey, pushHash) {
    if (!views[tabKey]) tabKey = 'assess';

    Object.keys(views).forEach(function (key) {
      var isTarget = key === tabKey;
      if (isTarget) {
        views[key].removeAttribute('hidden');
        views[key].classList.add('is-active');
      } else {
        views[key].setAttribute('hidden', '');
        views[key].classList.remove('is-active');
      }
    });

    navTabs.forEach(function (tab) {
      var active = tab.getAttribute('data-tab') === tabKey;
      tab.classList.toggle('is-active', active);
      if (active) {
        tab.setAttribute('aria-current', 'page');
      } else {
        tab.removeAttribute('aria-current');
      }
    });

    titleEl.textContent = screenMeta[tabKey].title;
    subtitleEl.textContent = screenMeta[tabKey].subtitle;
    document.title = screenMeta[tabKey].title + ' — PoshanAI';

    if (pushHash && window.location.hash !== '#' + tabKey) {
      window.history.replaceState(null, '', '#' + tabKey);
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  navTabs.forEach(function (tab) {
    tab.addEventListener('click', function () {
      switchTab(tab.getAttribute('data-tab'), true);
    });
  });

  window.addEventListener('hashchange', function () {
    var hash = window.location.hash.replace('#', '');
    if (views[hash]) switchTab(hash, false);
  });

  var initialHash = window.location.hash.replace('#', '');
  if (views[initialHash]) {
    switchTab(initialHash, false);
  }

  /* -----------------------------------------
   * 2. Quick Assessment Logic + Recent Checks
   * ----------------------------------------- */
  var state = {
    unit: 'months',
    sex: 'female',
    diversity: 'low'
  };

  var CHECK_SVG = '<svg class="icon icon-check" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 16.17 4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41Z"/></svg>';
  var ICONS = {
    healthy: '<path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2Zm-2 15-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8Z"/>',
    warning: '<path d="M1 21h22L12 2 1 21Zm12-3h-2v-2h2v2Zm0-4h-2v-4h2v4Z"/>',
    priority: '<path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2Zm1 15h-2v-2h2v2Zm0-4h-2V7h2v6Z"/>'
  };

  var formEl = document.getElementById('assessment-form');
  var ageInput = document.getElementById('age-input');
  var ageHint = document.getElementById('age-hint');
  var regionSelect = document.getElementById('region-select');
  var summaryCard = document.getElementById('assessment-summary-card');
  var staleIndicator = document.getElementById('stale-indicator');
  var bmiEl = document.getElementById('bmi-value');
  var badgeEl = document.getElementById('status-badge');
  var badgeIconEl = document.getElementById('status-badge-icon');
  var badgeTextEl = document.getElementById('status-badge-text');
  var guidanceEl = document.getElementById('guidance-text');
  var guidanceIconEl = document.getElementById('guidance-icon');
  var historyCard = document.getElementById('history-card');
  var historyList = document.getElementById('history-list');
  var clearHistoryBtn = document.getElementById('clear-history-btn');

  var STORAGE_KEY = 'poshanai_recent_checks_v1';
  var recentChecks = loadHistory();

  function loadHistory() {
    try {
      var raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch (e) {
      return [];
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(recentChecks));
    } catch (e) {
      // Ignore storage errors in restricted contexts
    }
  }

  function renderHistory() {
    if (!recentChecks.length) {
      historyCard.setAttribute('hidden', '');
      historyList.innerHTML = '';
      return;
    }

    historyCard.removeAttribute('hidden');
    historyList.innerHTML = recentChecks.map(function (item) {
      var pillClass = item.tier === 'Healthy'
        ? 'status-success'
        : (item.tier === 'Priority' ? 'status-priority' : 'status-warning');
      return (
        '<li class="history-item">' +
          '<div class="history-meta">' +
            '<span class="history-main tabular-nums">' + item.ageLabel + ' · ' + item.sex + ' · BMI ' + item.bmi + '</span>' +
            '<span class="history-sub">' + item.region + ' · ' + item.diversity + ' diversity</span>' +
          '</div>' +
          '<span class="history-pill ' + pillClass + '">' + item.tier + '</span>' +
        '</li>'
      );
    }).join('');
  }

  function markPending() {
    staleIndicator.removeAttribute('hidden');
  }

  function setCheckIcon(button, shouldShow) {
    var existing = button.querySelector('.icon-check');
    if (shouldShow && !existing) {
      button.insertAdjacentHTML('afterbegin', CHECK_SVG);
    } else if (!shouldShow && existing) {
      existing.remove();
    }
  }

  // Unit toggle with automatic conversion
  var unitButtons = document.querySelectorAll('.segment-btn');
  unitButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var nextUnit = btn.getAttribute('data-unit');
      if (nextUnit === state.unit) return;

      var val = parseFloat(ageInput.value);
      if (!isNaN(val) && val > 0) {
        ageInput.value = nextUnit === 'years'
          ? Math.max(1, Math.min(18, Math.round(val / 12)))
          : Math.max(1, Math.min(120, Math.round(val * 12)));
      }

      state.unit = nextUnit;
      ageInput.setAttribute('max', nextUnit === 'years' ? '18' : '120');
      ageInput.setAttribute('placeholder', nextUnit === 'years' ? 'e.g., 3' : 'e.g., 36');
      ageHint.textContent = nextUnit === 'years' ? '0–18 years' : '0–120 months';

      unitButtons.forEach(function (b) {
        var active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      markPending();
    });
  });

  // Sex pills
  var sexButtons = document.querySelectorAll('.choice-pill');
  sexButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      state.sex = btn.getAttribute('data-sex');
      sexButtons.forEach(function (b) {
        var active = b === btn;
        b.classList.toggle('is-selected', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
        setCheckIcon(b, active);
      });
      markPending();
    });
  });

  // Dietary Diversity pills (semantic tones)
  var diversityButtons = document.querySelectorAll('.diversity-pill');
  diversityButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      state.diversity = btn.getAttribute('data-diversity');
      diversityButtons.forEach(function (b) {
        var active = b === btn;
        var level = b.getAttribute('data-diversity');
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
        b.classList.remove('is-selected-low', 'is-selected-medium', 'is-selected-high');
        if (active) {
          b.classList.add('is-selected-' + level);
        }
        setCheckIcon(b, active);
      });
      markPending();
    });
  });

  ageInput.addEventListener('input', markPending);
  regionSelect.addEventListener('change', markPending);

  // Evaluate form
  formEl.addEventListener('submit', function (e) {
    e.preventDefault();
    var maxVal = state.unit === 'years' ? 18 : 120;
    var rawAge = parseFloat(ageInput.value);
    if (isNaN(rawAge) || rawAge < 0) rawAge = state.unit === 'years' ? 3 : 36;
    if (rawAge > maxVal) rawAge = maxVal;
    ageInput.value = rawAge;

    var ageMonths = state.unit === 'years' ? rawAge * 12 : rawAge;
    var baseBmi = state.diversity === 'high' ? 18.2 : (state.diversity === 'medium' ? 17.3 : 16.4);
    if (ageMonths < 24) baseBmi -= 0.8;
    if (state.sex === 'male') baseBmi += 0.2;
    var bmiFormatted = baseBmi.toFixed(1);
    bmiEl.textContent = bmiFormatted;

    var tier, badgeClass, iconPath, guidanceText, toneClass;
    if (state.diversity === 'high') {
      tier = 'Healthy';
      badgeClass = 'status-badge status-success';
      iconPath = ICONS.healthy;
      toneClass = 'icon guidance-icon tone-primary';
      guidanceText = 'Suggested: Continue balanced diet & routine growth tracking';
    } else if (state.diversity === 'low' && ageMonths < 24) {
      tier = 'Priority';
      badgeClass = 'status-badge status-priority';
      iconPath = ICONS.priority;
      toneClass = 'icon guidance-icon tone-priority';
      guidanceText = 'Suggested: Refer to nearest health facility for clinical evaluation';
    } else if (state.diversity === 'low') {
      tier = 'At Risk';
      badgeClass = 'status-badge status-warning';
      iconPath = ICONS.warning;
      toneClass = 'icon guidance-icon tone-warning';
      guidanceText = 'Suggested: Nutrition counseling & 2-week growth follow-up';
    } else {
      tier = 'At Risk';
      badgeClass = 'status-badge status-warning';
      iconPath = ICONS.warning;
      toneClass = 'icon guidance-icon tone-primary';
      guidanceText = 'Suggested: Encourage daily pulses & greens; recheck next month';
    }

    badgeEl.className = badgeClass;
    badgeIconEl.innerHTML = iconPath;
    badgeTextEl.textContent = tier;
    guidanceIconEl.setAttribute('class', toneClass);
    guidanceEl.textContent = guidanceText;

    staleIndicator.setAttribute('hidden', '');
    summaryCard.classList.remove('animate-pulse-enter');
    void summaryCard.offsetWidth;
    summaryCard.classList.add('animate-pulse-enter');

    // Save to recent checks (keep latest 5)
    recentChecks.unshift({
      ageLabel: rawAge + (state.unit === 'years' ? ' yr' : ' mo'),
      sex: state.sex === 'female' ? 'Female' : 'Male',
      region: regionSelect.value,
      diversity: state.diversity.charAt(0).toUpperCase() + state.diversity.slice(1),
      bmi: bmiFormatted,
      tier: tier
    });
    if (recentChecks.length > 5) recentChecks = recentChecks.slice(0, 5);
    saveHistory();
    renderHistory();
  });

  clearHistoryBtn.addEventListener('click', function () {
    recentChecks = [];
    saveHistory();
    renderHistory();
  });

  renderHistory();

  /* -----------------------------------------
   * 3. Community Patterns Filtering
   * ----------------------------------------- */
  var filterButtons = document.querySelectorAll('.filter-chip');
  var patternCards = document.querySelectorAll('.pattern-card');
  var filterSummary = document.getElementById('filter-summary');

  filterButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var filter = btn.getAttribute('data-filter');
      var label = btn.getAttribute('data-label');

      filterButtons.forEach(function (b) {
        var active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
        setCheckIcon(b, active);
      });

      var count = 0;
      var totalShare = 0;
      patternCards.forEach(function (card) {
        var tags = (card.getAttribute('data-tags') || '').split(' ');
        if (filter === 'all' || tags.indexOf(filter) !== -1) {
          card.removeAttribute('hidden');
          card.classList.remove('animate-pulse-enter');
          void card.offsetWidth;
          card.classList.add('animate-pulse-enter');
          count += 1;
          totalShare += parseInt(card.getAttribute('data-share') || '0', 10);
        } else {
          card.setAttribute('hidden', '');
        }
      });

      var noun = count === 1 ? 'pattern' : 'patterns';
      filterSummary.textContent = 'Showing ' + count + ' ' + noun + ' · ' + totalShare + '% of total cohort (' + label + ')';
    });
  });
})();
