/* ═══════════════════════════════════════════════════════════
   CropAI — Main JavaScript
   ═══════════════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', function () {

    // ─── Navbar Scroll Effect ───────────────────────────────
    const navbar = document.getElementById('navbar');
    
    function handleScroll() {
        if (window.scrollY > 20) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }
    }
    
    window.addEventListener('scroll', handleScroll, { passive: true });
    handleScroll();

    // ─── Mobile Nav Toggle ──────────────────────────────────
    const navToggle = document.getElementById('nav-toggle');
    const navLinks = document.getElementById('nav-links');

    if (navToggle && navLinks) {
        navToggle.addEventListener('click', function () {
            navLinks.classList.toggle('open');
            const icon = navToggle.querySelector('i');
            if (navLinks.classList.contains('open')) {
                icon.classList.replace('fa-bars', 'fa-times');
            } else {
                icon.classList.replace('fa-times', 'fa-bars');
            }
        });

        // Close nav on link click
        navLinks.querySelectorAll('.nav-link').forEach(function (link) {
            link.addEventListener('click', function () {
                navLinks.classList.remove('open');
                const icon = navToggle.querySelector('i');
                icon.classList.replace('fa-times', 'fa-bars');
            });
        });
    }

    // ─── Range Slider Live Updates ──────────────────────────
    const rangeConfigs = {
        temperature: { suffix: '°C', decimals: 1 },
        humidity: { suffix: '%', decimals: 1 },
        rainfall: { suffix: ' mm', decimals: 0 },
        fertilizer: { suffix: ' kg/ha', decimals: 0 },
    };

    Object.entries(rangeConfigs).forEach(function ([id, config]) {
        const slider = document.getElementById(id);
        const display = document.getElementById(id + '-value');

        if (slider && display) {
            function updateValue() {
                const val = parseFloat(slider.value);
                display.textContent = val.toFixed(config.decimals) + config.suffix;

                // Update slider track fill
                const min = parseFloat(slider.min);
                const max = parseFloat(slider.max);
                const percent = ((val - min) / (max - min)) * 100;
                slider.style.background =
                    'linear-gradient(to right, #00d4ff 0%, #7c3aed ' +
                    percent + '%, rgba(255,255,255,0.08) ' +
                    percent + '%)';
            }

            slider.addEventListener('input', updateValue);
            updateValue(); // Set initial
        }
    });

    // ─── Smooth Scroll for CTA ──────────────────────────────
    const heroCta = document.getElementById('hero-cta');
    if (heroCta) {
        heroCta.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.getElementById('predict-form');
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    }

    // ─── Form Validation ────────────────────────────────────
    const form = document.getElementById('prediction-form');
    if (form) {
        form.addEventListener('submit', function (e) {
            const cropType = document.getElementById('crop_type');
            const soilType = document.getElementById('soil_type');

            if (!cropType.value) {
                e.preventDefault();
                cropType.focus();
                cropType.style.borderColor = '#ff6b6b';
                setTimeout(function () { cropType.style.borderColor = ''; }, 2000);
                return;
            }

            if (!soilType.value) {
                e.preventDefault();
                soilType.focus();
                soilType.style.borderColor = '#ff6b6b';
                setTimeout(function () { soilType.style.borderColor = ''; }, 2000);
                return;
            }

            // Show loading state
            const btn = document.getElementById('predict-btn');
            if (btn) {
                btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> <span>Predicting...</span>';
                btn.disabled = true;
            }
        });
    }

    // ─── Intersection Observer for Animations ───────────────
    const animatedElements = document.querySelectorAll(
        '.animate-fade-in-up, .animate-fade-in-right'
    );

    if ('IntersectionObserver' in window) {
        const observer = new IntersectionObserver(
            function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        entry.target.style.animationPlayState = 'running';
                        observer.unobserve(entry.target);
                    }
                });
            },
            { threshold: 0.1 }
        );

        animatedElements.forEach(function (el) {
            el.style.animationPlayState = 'paused';
            observer.observe(el);
        });
    }

    // ─── Card Hover Tilt Effect ─────────────────────────────
    const cards = document.querySelectorAll(
        '.feature-card, .hero-stat-card, .metric-card'
    );

    cards.forEach(function (card) {
        card.addEventListener('mousemove', function (e) {
            const rect = card.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const centerX = rect.width / 2;
            const centerY = rect.height / 2;
            const rotateX = (y - centerY) / 20;
            const rotateY = (centerX - x) / 20;

            card.style.transform =
                'perspective(1000px) rotateX(' +
                rotateX + 'deg) rotateY(' +
                rotateY + 'deg) translateY(-4px)';
        });

        card.addEventListener('mouseleave', function () {
            card.style.transform = '';
        });
    });

    // ─── Dynamic Background Particles ───────────────────────
    const particlesContainer = document.getElementById('bg-particles');
    if (particlesContainer) {
        for (var i = 0; i < 30; i++) {
            var particle = document.createElement('div');
            particle.style.cssText =
                'position:absolute;' +
                'width:' + (Math.random() * 4 + 1) + 'px;' +
                'height:' + (Math.random() * 4 + 1) + 'px;' +
                'background:rgba(0,212,255,' + (Math.random() * 0.3 + 0.05) + ');' +
                'border-radius:50%;' +
                'left:' + Math.random() * 100 + '%;' +
                'top:' + Math.random() * 100 + '%;' +
                'animation:particleFloat ' +
                (Math.random() * 10 + 10) + 's ease-in-out infinite;' +
                'animation-delay:-' + (Math.random() * 10) + 's;';
            particlesContainer.appendChild(particle);
        }

        // Add particle animation
        if (!document.getElementById('particle-style')) {
            var style = document.createElement('style');
            style.id = 'particle-style';
            style.textContent =
                '@keyframes particleFloat {' +
                '  0%, 100% { transform: translate(0, 0); opacity: 0.3; }' +
                '  25% { transform: translate(20px, -30px); opacity: 0.8; }' +
                '  50% { transform: translate(-10px, -60px); opacity: 0.4; }' +
                '  75% { transform: translate(15px, -30px); opacity: 0.7; }' +
                '}';
            document.head.appendChild(style);
        }
    }
});
