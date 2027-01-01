---
permalink: /
title: "A Sampler's Odyssey"
subtitle: "On the discipline of exploration, the wisdom of selection, the geometry of coupling, the harmony of interactions, and the limits of intelligence."
excerpt: "what is this?"
author_profile: true
layout: home
---

<!---  <p align="center"> <img class="img-circle img-200" width="100%" src="images/monte_carlo_city.png"></p> -->
<div class="banner">
  <video autoplay loop muted playsinline poster="/images/odyssey_poster.png" aria-label="Particle animation of the Odyssey">
    <source src="/images/odyssey_v4.mp4" type="video/mp4">
  </video>
</div>
<script>
  // CSS filters on a playing video can freeze it after a few seconds.
  // In dark mode, copy each frame onto a canvas and invert that instead.
  (function () {
    var banner = document.querySelector('.banner');
    var video = banner && banner.querySelector('video');
    if (!video) return;
    var canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    banner.appendChild(canvas);
    var ctx = canvas.getContext('2d');
    var poster = new Image();
    poster.src = video.getAttribute('poster') || '';

    function dark() {
      return document.documentElement.getAttribute('data-theme') === 'dark';
    }
    function paint(source, w, h) {
      if (!w || !h) return false;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if ('filter' in ctx) ctx.filter = 'invert(1) hue-rotate(180deg)';
      ctx.drawImage(source, 0, 0, w, h);
      if ('filter' in ctx) ctx.filter = 'none';
      banner.classList.add('banner-dark');
      return true;
    }
    function frame() {
      if (dark()) {
        if (video.readyState >= 2) paint(video, video.videoWidth, video.videoHeight);
        else if (poster.complete) paint(poster, poster.naturalWidth, poster.naturalHeight);
      } else {
        banner.classList.remove('banner-dark');
      }
      requestAnimationFrame(frame);
    }
    poster.onload = function () {
      if (dark() && video.readyState < 2) paint(poster, poster.naturalWidth, poster.naturalHeight);
    };
    frame();
  })();
</script>


<!---   The blogger is dedicated to transformer-based options trading and hedging.  -->

<!---   The blogger is interested in inference-time reasoning and agents for LLMs. He also shares research ideas he finds insightful and occasional updates on his own work.--> 

<!-- <p class="intro">I design principled samplers that harness sample diversity and complementary strengths to unlock stronger and faster reasoning, more capable agents, and safer AI systems.</p> -->

<div class="section highlight">
  <p class="section-label">Research Highlight</p>
  <p class="highlight-title"><a href="https://arxiv.org/pdf/2609.38104">Parallel Power Tempering</a></p>
  <p>9B on par with GPT-5 / Opus 4.5: no post-training, no jagged intelligence, runs locally. <a href="https://x.com/dwgreyman/status/2105678892010725770">[X]</a></p>
  <!-- <p class="highlight-title"><a href="https://arxiv.org/pdf/2610.13171">Predictive Subtree Prefetching</a></p>
  <p>Speculative execution for sequential MCMC: ~2× faster LLM power sampling. <a href="https://nan-jiang-group.github.io/PreSTO/">[Project]</a> <a href="https://x.com/dwgreyman/status/2109681193222361420">[X]</a></p>
  <p class="highlight-title"><a href="https://arxiv.org/pdf/2605.25123">Trust-Region Twisted SMC</a></p>
  <p>Stabler twisted SMC for text and image diffusion alignment, no weight updates.</p> -->
</div>

<div class="section">
  <h2>Research Interests</h2>
  <div class="interests">
    <div>
      <h3>Test-Time Sampling</h3>
      <p><a href="https://arxiv.org/pdf/2609.38104">PPT</a> · <a href="https://arxiv.org/pdf/2610.13171">PreSTO</a> · <a href="https://arxiv.org/pdf/2605.25123">TRI-TSMC</a></p>
    </div>
    <div>
      <h3>Monte Carlo Methods</h3>
      <p><span class="item">DeepPT <a href="https://arxiv.org/pdf/2008.05367">I</a>/<a href="https://arxiv.org/pdf/2010.01084">II</a>/<a href="https://arxiv.org/pdf/2211.10837">III</a></span> · <span class="item"><a href="https://link.springer.com/article/10.1007/s11222-022-10120-3">AW</a> <a href="https://arxiv.org/pdf/2202.09867">i</a> <a href="https://arxiv.org/pdf/2010.09800">Contour</a></span></p>
    </div>
    <div>
      <h3>Diffusion Models</h3>
      <p><a href="https://gdpo.github.io/">GDPO</a> · <a href="https://laaaarrywang.github.io/Self-Correcting-Discrete-Diffusion/">SCDD</a> · <a href="https://arxiv.org/pdf/2405.04795">VSDM</a></p>
    </div>
  </div>
</div>

<div class="section footer">
  <ul class="links">
    <li><a href="https://scholar.google.com/citations?user=IYiyxssAAAAJ&hl=en" target="_blank" rel="noopener" aria-label="Scholar" title="Scholar"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 10L12 5 2 10l10 5 10-5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/><path d="M22 10v6"/></svg></a></li>
    <li><a href="https://github.com/WayneDW" target="_blank" rel="noopener" aria-label="GitHub" title="GitHub"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"/></svg></a></li>
    <li><a href="https://twitter.com/dwgreyman" target="_blank" rel="noopener" aria-label="Twitter" title="Twitter"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 3a10.9 10.9 0 0 1-3.14 1.53 4.48 4.48 0 0 0-7.86 3v1A10.66 10.66 0 0 1 3 4s-4 9 5 13a11.64 11.64 0 0 1-7 2c9 5 20 0 20-11.5a4.5 4.5 0 0 0-.08-.83A7.72 7.72 0 0 0 23 3z"/></svg></a></li>
    <li><a href="https://openreview.net/profile?id=~Wei_Deng1" target="_blank" rel="noopener" aria-label="OpenReview" title="OpenReview"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/></svg></a></li>
  </ul>
  <div class="about">
    <p>Contact: firstnamelastname056@gmail.com · Always looking for tennis partners in NJ.</p>
  </div>
  <p class="quote">La pensée n'est qu'un éclair au milieu d'une longue nuit. Mais c'est cet éclair qui est tout.</p>
  <p class="quote-author">— Henri Poincaré</p>
</div>

<!--- He earned his Ph.D. in 2021 from Purdue and previously worked at Baidu 12-15. I actively contribute to open-source projects such as [Contour Sampler in JAX](https://github.com/blackjax-devs/blackjax) and [NLP in Finance](https://github.com/WayneDW/Sentiment-Analysis-in-Event-Driven-Stock-Price-Movement-Prediction). -->

<!---  I got my Ph.D. in applied math at Purdue University in Dec 2021 and my thesis is <a href="https://hammer.purdue.edu/articles/thesis/Non-convex_Bayesian_Learning_via_Stochastic_Gradient_Markov_Chain_Monte_Carlo/17161718" target="">Non-convex Bayesian Learning via Stochastic Gradient MCMC</a>. 

Interns I (* directly) work with: [Shikai Fang\*](https://users.cs.utah.edu/~shikai/), [Yixin Tan\*](https://scholar.google.com/citations?user=3AGaybIAAAAJ&hl=zh-CN), [Kevin Rojas\*](https://kevinrojas1499.github.io/), [Marin Biloš](https://scholar.google.com/citations?user=2WDzslAAAAAJ&hl=en), [Sarthak Mittal](https://sarthmit.github.io/).  -->

<!--
🔥 Welcome! [Diffusion Alignment via Twisted SMC](https://arxiv.org/pdf/2605.25123) — Trust-region updates for twisting policy


🔥 Welcome! [Self-Correcting Discrete Diffusion](https://arxiv.org/pdf/2603.02230) — A clean multi-step BERT w/o remasks. ICML'26 [\[Link\]](https://laaaarrywang.github.io/Self-Correcting-Discrete-Diffusion/)


🔥 Welcome! [Group Diffusion Policy Optimization](https://arxiv.org/pdf/2510.08554) — dLLM reasoning in math and coding. ICLR'26 [\[Link\]](https://gdpo.github.io/)


🔥 Welcome! [Ultra-Fast Language Generation](https://www.arxiv.org/pdf/2509.25035) — 60× faster than GPT-2, same quality. ICLR'26 [\[X\]](https://x.com/jiqizhixin/status/1984549725471691216)  -->




<!-- <li><a href="https://hammer.purdue.edu/articles/thesis/Non-convex_Bayesian_Learning_via_Stochastic_Gradient_Markov_Chain_Monte_Carlo/17161718" target="_blank"  class="deep-blue">Thesis</a></li> -->




<!--  Reviewers: ICML, NeurIPS, ICLR, AISTAT, AAAI, IJCAI. -->
