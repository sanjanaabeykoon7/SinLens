/* Chrome for the page: theme, nav state, reveals, count-up, eased anchor scroll.
 *
 * Everything here is deliberately cheap. Reveals and the marquee animate only
 * opacity and transform so they stay on the compositor, scroll listeners are
 * passive, and nothing runs a rAF loop except the anchor scroll, which stops as
 * soon as it arrives. Native scrolling is left alone on purpose -- hijacking the
 * wheel would cost a composited transform every frame forever and would compete
 * with TensorFlow for the CPU during recognition.
 */
(function () {
  'use strict';

  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------- theme --- */

  var themeBtn = document.getElementById('themeBtn');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var root = document.documentElement;
      var next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('sinlens-theme', next); } catch (e) {}
    });
  }

  /* --------------------------------------------------------------- nav --- */

  var nav = document.getElementById('nav');
  if (nav) {
    var ticking = false;
    var onScroll = function () {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function () {
        nav.classList.toggle('is-stuck', window.scrollY > 40);
        ticking = false;
      });
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  /* ----------------------------------------------------- eased scrolling -- */

  // A slow, confident ease is most of what makes a page feel expensive. Native
  // `scroll-behavior: smooth` is not tunable, so this does the easing itself
  // and hands control straight back once it arrives.
  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function scrollToTarget(target) {
    var top = target.getBoundingClientRect().top + window.scrollY;
    // Anything that is not the hero sits under the fixed nav.
    if (!target.classList.contains('hero')) top -= 70;

    if (reduceMotion) { window.scrollTo(0, top); return; }

    var start = window.scrollY;
    var distance = top - start;
    if (Math.abs(distance) < 2) return;

    var duration = Math.min(1100, Math.max(450, Math.abs(distance) * 0.5));
    var began = null;

    requestAnimationFrame(function step(now) {
      if (began === null) began = now;
      var t = Math.min(1, (now - began) / duration);
      window.scrollTo(0, start + distance * easeInOutCubic(t));
      if (t < 1) requestAnimationFrame(step);
    });
  }

  document.addEventListener('click', function (e) {
    var link = e.target.closest('a[href^="#"]');
    if (!link) return;
    var id = link.getAttribute('href');
    if (id === '#' || id.length < 2) return;
    var target = document.querySelector(id);
    if (!target) return;
    e.preventDefault();
    scrollToTarget(target);
    // Keep the URL honest without triggering the browser's own jump.
    if (history.replaceState) history.replaceState(null, '', id);
  });

  /* ----------------------------------------------------------- reveals --- */

  var revealables = document.querySelectorAll('.reveal');

  if (reduceMotion || !('IntersectionObserver' in window)) {
    revealables.forEach(function (el) { el.classList.add('is-in'); });
  } else {
    var revealObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-in');
        revealObserver.unobserve(entry.target);   // one-shot; never re-hides
      });
    }, { rootMargin: '0px 0px -12% 0px', threshold: 0.1 });

    revealables.forEach(function (el) { revealObserver.observe(el); });
  }

  /* ---------------------------------------------------------- count-up --- */

  var counters = document.querySelectorAll('[data-count]');

  function runCounter(el) {
    var to = parseFloat(el.dataset.count);
    var decimals = parseInt(el.dataset.decimals || '0', 10);
    var suffix = el.dataset.suffix || '';

    if (reduceMotion) { el.textContent = to.toFixed(decimals) + suffix; return; }

    var duration = 1400;
    var began = null;

    requestAnimationFrame(function step(now) {
      if (began === null) began = now;
      var t = Math.min(1, (now - began) / duration);
      // Ease-out quart: fast start, long settle. Reads as precision rather
      // than as a slot machine.
      var eased = 1 - Math.pow(1 - t, 4);
      el.textContent = (to * eased).toFixed(decimals) + suffix;
      if (t < 1) requestAnimationFrame(step);
    });
  }

  if (!('IntersectionObserver' in window)) {
    counters.forEach(runCounter);
  } else {
    var countObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        runCounter(entry.target);
        countObserver.unobserve(entry.target);
      });
    }, { threshold: 0.5 });

    counters.forEach(function (el) { countObserver.observe(el); });
  }

  /* ----------------------------------------------------------- marquee --- */

  // The CSS loop translates the track by exactly -50%, which only reads as
  // seamless because the template renders the character list twice. Pause it
  // when off-screen so an idle background tab is not animating.
  if ('IntersectionObserver' in window) {
    var tracks = document.querySelectorAll('.marquee__track');
    if (tracks.length) {
      var marqueeObserver = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          entry.target.style.animationPlayState =
            entry.isIntersecting ? 'running' : 'paused';
        });
      }, { threshold: 0 });
      tracks.forEach(function (t) { marqueeObserver.observe(t); });
    }
  }
})();
