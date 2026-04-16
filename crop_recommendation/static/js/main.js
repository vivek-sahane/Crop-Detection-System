// Basic input validation
document.addEventListener('DOMContentLoaded', function() {
    let inputs = document.querySelectorAll('input[type="number"]');
    inputs.forEach(input => {
        input.addEventListener('input', function() {
            let min = 0;
            let max = 300; // general max
            if (this.name === 'ph') max = 14;
            if (this.name === 'humidity' || this.name === 'temperature') max = 100;
            if (this.value < min) this.value = min;
            if (this.value > max) this.value = max;
        });
    });
});